#!/usr/bin/env python
"""
CÂMERAS NO FORMATO DO DATASET DO WLA — cabeça estéreo (ZED) + punhos (RealSense), 640x480, 30 fps
===============================================================================================
Uma mensagem por quadro na porta 5555 (mesmo formato ZMQ/JSON/JPEG-base64 do
`full_realsenser_server.py`, array RGB codificado como lá), com as chaves do dataset:

  head_stereo_left   ZED (Stereolabs, UVC): olho ESQUERDO, cru (sem retificar), recorte central
  head_stereo_right  4:3 de 1280x720 -> 640x480. É a câmera de cabeça do WLA (config nova:
                     `head_stereo_left` cru, não o `_rec`).
  wrist_left         RealSense do punho esquerdo, cor 640x480
  wrist_right        RealSense do punho direito (141722078588), cor 640x480
  head_camera        a D435i da cabeça, cor 640x480 (quem já lê a head_camera segue igual)

Cada câmera roda na sua thread e é opcional: a que não estiver ligada (ou cair) só some da
mensagem, e volta sozinha quando reconectar. O publicador manda o quadro mais novo de cada uma.

    python cameras_wla_server.py                       # tudo que achar
    python cameras_wla_server.py --sem-zed --sem-punhos
    python cameras_wla_server.py --zed-invertida --sem-cabeca-realsense   # como está montado no Prometheus

ZED DE CABEÇA PARA BAIXO (--zed-invertida): girar o quadro lado a lado INTEIRO em 180° antes de
separar resolve as duas coisas de uma vez — cada olho fica de pé, e as metades trocam de lugar,
então a lente que ficou à direita do robô volta a ser o head_stereo_left.

Cada mensagem leva também "servidor": versão, início, configuração e estado de cada câmera
(o painel de diagnóstico :8095 mostra, para conferir que a versão nova subiu).
"""
import argparse
import base64
import glob
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
import zmq

sys.path.insert(0, str(Path(__file__).parent))
from sim.sensor_utils import ImageUtils, SensorServer  # noqa: E402

W, H, FPS = 640, 480, 30
VERSAO = "2026-11-12c: D435i capturam em 640x360, codificação por câmera, PNG cru 1 a cada 3; --cabeca-realsense-como-zed (D435i no lugar da ZED, com profundidade medida)"
# Modos da ZED (UVC, olhos lado a lado). Em 2560x720@30 ~25% dos quadros chegavam CORROMPIDOS (buffer
# incompleto: a imagem "escorrega" e mistura dois quadros) mesmo com a ZED sozinha no USB; em VGA ~6%.
# O WLA reduz tudo para 448x320, então VGA (672x376 por olho) não perde nada que ele use.
MODOS_ZED = {"vga": (1344, 376), "hd": (2560, 720)}
SERIAL_CABECA = "327122071538"
SERIAL_PUNHO_DIR = "141722078588"
SERIAL_PUNHO_ESQ = "138422074380"
SERIAL_PANORAMICA = "241122075180"   # 10/11: D435i em cima da cabeça — visão aberta da sala (orquestrador / ER-1)


def largo_4x3(img):
    """Olho INTEIRO (16:9, ~90° de FOV horizontal na ZED 1) reduzido para 640 de largura e completado
    com faixas pretas em cima/embaixo até 480. A câmera da cabeça do dataset tem ~100° (focal ≈ 280 px
    em 640, medido projetando as garras com a pose gravada em state_d435); o recorte central 4:3 deixava
    a ZED com ~73° — 1,5x de zoom em relação ao que o modelo viu no treino."""
    ih, iw = img.shape[:2]
    nh = int(round(ih * W / iw))
    img = cv2.resize(img, (W, nh), interpolation=cv2.INTER_AREA)
    topo = (H - nh) // 2
    return cv2.copyMakeBorder(img, topo, H - nh - topo, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def para_4x3(img):
    ih, iw = img.shape[:2]
    nw = int(round(ih * 4 / 3))
    if nw < iw:
        img = img[:, (iw - nw) // 2:(iw - nw) // 2 + nw]
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA) if img.shape[:2] != (H, W) else img


def _codifica(v):
    if v.dtype == np.uint16:   # PNG de 16 bits com compressão LEVE (nível 1): 3x mais rápido, mesmos valores
        return base64.b64encode(cv2.imencode(".png", v, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]).decode("utf-8")
    return ImageUtils.encode_image(v)


PNG_A_CADA = 3
# 12/11: as duas D435i (cabeça e panorâmica) capturam JÁ em 640x360 (cor + profundidade), que é o tamanho em que as
# imagens saem. Em 1280x720 eram 4x mais dados no USB (3 RealSense no mesmo hub) e 4x mais conta no alinhamento, e
# nenhuma câmera chegava a 30 quadros/s. Se a câmera recusar o modo, cai sozinha para o 1280x720 de antes.
MODOS_D435 = [(640, 360), (1280, 720)]
_CODIFICA = ThreadPoolExecutor(max_workers=6, thread_name_prefix="codifica")


class Fonte:
    def __init__(self, nomes):
        self.nomes = nomes           # chaves que esta fonte publica
        self.quadros = {}            # chave -> RGB (H, W, 3)
        self.t = 0.0
        self.n = 0
        self.estado = "iniciando"
        self.lock = threading.Lock()

    def poe(self, **quadros):
        # 12/11: o JPEG/PNG de cada quadro é feito AQUI, na thread da câmera (o OpenCV solta o GIL: as câmeras
        # codificam em paralelo). Antes o laço que publica codificava as 8 imagens sozinho e só dava ~12 Hz.
        # Fonte com várias imagens (cabeça: 4): as imagens são codificadas AO MESMO TEMPO (_CODIFICA).
        # As profundidades CRUAS em PNG de 16 bits (8-11 ms cada: o passo mais caro) vão 1 a cada 3 quadros; nos
        # outros repete a última (quem usa — marcar objetos, calibrar — não precisa de 30 Hz).
        velho = getattr(self, "cod", {})
        fazer = {k: v for k, v in quadros.items()
                 if not (v.dtype == np.uint16 and k in velho and self.n % PNG_A_CADA)}
        if len(fazer) > 1:
            fut = {k: _CODIFICA.submit(_codifica, v) for k, v in fazer.items()}
            cod = {k: f.result() for k, f in fut.items()}
        else:
            cod = {k: _codifica(v) for k, v in fazer.items()}
        for k in quadros:
            if k not in cod:
                cod[k] = velho[k]
        with self.lock:
            self.quadros = quadros
            self.cod = cod
            self.t = time.time()
            self.n += 1

    def pega_cod(self):
        with self.lock:
            return dict(getattr(self, "cod", {})), self.t

    def pega(self):
        with self.lock:
            return dict(self.quadros), self.t


class RealSense(Fonte):
    def __init__(self, nome, serial, invertida=False):
        super().__init__([nome])
        self.nome, self.serial, self.invertida = nome, serial, invertida
        threading.Thread(target=self._laco, daemon=True, name=nome).start()

    def _laco(self):
        while True:
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, W, H, rs.format.rgb8, FPS)
            try:
                prof = pipe.start(cfg)
                for s in prof.get_device().query_sensors():
                    if s.supports(rs.option.auto_exposure_priority):
                        s.set_option(rs.option.auto_exposure_priority, 0)   # mantém 30 fps
                self.estado = "ok"
                print(f"[{self.nome}] RealSense {self.serial} ok ({W}x{H}@{FPS})", flush=True)
                while True:
                    f = pipe.wait_for_frames(timeout_ms=2000).get_color_frame()
                    if f:
                        img = np.asanyarray(f.get_data())
                        # montada de cabeça para baixo no suporte: gira 180°
                        img = cv2.rotate(img, cv2.ROTATE_180) if self.invertida else img.copy()
                        self.poe(**{self.nome: img})
            except Exception as e:  # noqa: BLE001
                if self.estado != f"erro: {e}":
                    print(f"[{self.nome}] RealSense {self.serial}: {e} — tento de novo em 3 s", flush=True)
                self.estado = f"erro: {e}"
                try:
                    pipe.stop()
                except Exception:
                    pass
                time.sleep(3)


class Panoramica(Fonte):
    """10/11: a D435i nova, EM CIMA da cabeça (complementa a da cabeça: vê a sala inteira). Cor 1280x720 a 15 fps,
    publicada em 960x540 como head_panoramica — o ER-1 acha objetos nela. Guarda os intrínsecos (já na escala 960x540)
    para a calibração com a câmera antiga e com o lidar."""
    LARG, ALT = 640, 360   # 12/11: era 960x540 (de 1280x720); agora o mesmo tamanho da câmera da cabeça

    def __init__(self, serial):
        # + head_panoramica_depth: profundidade em mm ALINHADA à cor, 640x360 (calibração com o lidar / 3D)
        super().__init__(["head_panoramica", "head_panoramica_depth"])
        self.serial, self.intrinsecos = serial, None
        threading.Thread(target=self._laco, daemon=True, name="head_panoramica").start()

    def _laco(self):
        while True:
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(self.serial)
            modos = getattr(self, "modos", None) or list(MODOS_D435)
            self.modos, (cw, ch), ligou = modos, modos[0], False
            cfg.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, 15)
            cfg.enable_stream(rs.stream.depth, cw, ch, rs.format.z16, 15)
            alinha = rs.align(rs.stream.color)
            try:
                prof = pipe.start(cfg)
                ligou = True
                esc_mm = prof.get_device().first_depth_sensor().get_depth_scale() * 1000.0
                k = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                e, ep = self.LARG / float(k.width), 640.0 / float(k.width)
                self.intrinsecos = {"fx": k.fx * e, "fy": k.fy * e, "cx": k.ppx * e, "cy": k.ppy * e,
                                    "w": self.LARG, "h": self.ALT, "coefs": list(k.coeffs), "serial": self.serial,
                                    "prof": {"fx": k.fx * ep, "fy": k.fy * ep, "cx": k.ppx * ep, "cy": k.ppy * ep, "w": 640, "h": 360}}
                self.estado = "ok"
                print(f"[head_panoramica] D435i {self.serial} ok ({cw}x{ch}@15 -> {self.LARG}x{self.ALT})", flush=True)
                while True:
                    fs = alinha.process(pipe.wait_for_frames(timeout_ms=3000))
                    f, d = fs.get_color_frame(), fs.get_depth_frame()
                    if f and d:
                        img = cv2.resize(np.asanyarray(f.get_data()), (self.LARG, self.ALT), interpolation=cv2.INTER_AREA)
                        d16 = cv2.resize(np.asanyarray(d.get_data()), (640, 360), interpolation=cv2.INTER_NEAREST)   # 12/11: reduz antes
                        mm = np.clip(d16.astype(np.float32) * esc_mm, 0, 65535).astype(np.uint16)
                        self.poe(head_panoramica=img, head_panoramica_depth=mm)
            except Exception as e:  # noqa: BLE001
                if not ligou and len(self.modos) > 1:
                    print(f"[head_panoramica] modo {cw}x{ch} recusado ({e}): tento {self.modos[1]}", flush=True)
                    self.modos = self.modos[1:]
                if self.estado != f"erro: {e}":
                    print(f"[head_panoramica] {self.serial}: {e} — tento de novo em 3 s", flush=True)
                self.estado = f"erro: {e}"
                try:
                    pipe.stop()
                except Exception:
                    pass
                time.sleep(3)


# 05/11: a D435i da cabeça NO LUGAR da ZED (--cabeca-realsense-como-zed), para testar o WLA sem a ZED. O modelo aprendeu
# com a ZED "largo" (olho inteiro ~90° reduzido a 640 de largura, faixas pretas): a D435i tem ~69° na cor 16:9, então a
# imagem dela é REDUZIDA por tan(69/2)/tan(90/2) ~= 0,69 e centralizada no quadro preto 640x480 -- os objetos ficam com o
# mesmo tamanho em pixels que na ZED. A profundidade MEDIDA (alinhada à cor) sai no MESMO formato do head_depth do
# treino (TURBO de 1/Z em 0,3-1,2 m, sem medida = preto; profundidade_hibrida.colore), na mesma geometria.
FOV_ZED_GRAUS, FOV_D435_GRAUS = 90.0, 69.4


def colore_prof(Z, faixa=(0.3, 1.2)):
    perto, longe = faixa
    ok = np.isfinite(Z)
    v = (1.0 / np.where(ok, Z, np.inf) - 1.0 / longe) / (1.0 / perto - 1.0 / longe)
    u8 = (np.clip(v, 0, 1) * 255).astype(np.uint8)
    rgb = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)[:, :, ::-1]
    rgb[~ok] = 0
    return np.ascontiguousarray(rgb)


_LUT_PROF = {}


def colore_prof_mm(d16, escala, faixa=(0.3, 1.2)):
    """12/11: o mesmo colore_prof, a partir da profundidade INTEIRA (uint16, 0 = sem medida) por TABELA: a conta de
    cada valor possível é feita uma vez (65536 entradas) e o quadro só consulta. Era o passo mais caro da cabeça."""
    ch = (float(escala), faixa)
    if ch not in _LUT_PROF:
        perto, longe = faixa
        Z = np.arange(65536, dtype=np.float32) * np.float32(escala)
        Z[0] = np.inf
        v = (1.0 / Z - 1.0 / longe) / (1.0 / perto - 1.0 / longe)
        u8 = (np.clip(v, 0, 1) * 255).astype(np.uint8)
        lut = np.ascontiguousarray(cv2.applyColorMap(u8.reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0, ::-1])
        lut[0] = 0
        _LUT_PROF[ch] = lut
    return np.take(_LUT_PROF[ch], d16, axis=0)   # (np.take: 3x mais rápido que lut[d16])


def no_quadro_da_zed(img, interp, enquadramento="escala"):
    """16:9 da D435i -> 640x480 preto. "escala": reduzida para a MESMA escala angular da ZED largo (objetos do tamanho
    que o modelo viu, borda preta em volta); "largo": a largura inteira, como a ZED largo (faixas só em cima e
    embaixo; objetos ~1,45x maiores que na ZED)."""
    f = 1.0 if enquadramento == "largo" else \
        np.tan(np.radians(FOV_D435_GRAUS / 2)) / np.tan(np.radians(FOV_ZED_GRAUS / 2))
    nw = int(round(W * f))
    nh = int(round(nw * img.shape[0] / img.shape[1]))
    peq = cv2.resize(img, (nw, nh), interpolation=interp)
    fundo = np.zeros((H, W) + img.shape[2:], img.dtype)
    if img.dtype.kind == "f":
        fundo[:] = np.nan
    y, x = (H - nh) // 2, (W - nw) // 2
    fundo[y:y + nh, x:x + nw] = peq
    return fundo


class CabecaRealSenseComoZed(Fonte):
    def __init__(self, serial, enquadramento="escala", crus=False):
        # crus (05/11, SLAM/FAST-LIVO2): também a cor CRUA 640x360 (head_d435_raw, sem redução/borda; intrínsecos de
        # fábrica no status) e a profundidade CRUA em mm 640x360 uint16 (head_d435_depth, PNG) para a calibração
        # câmera-lidar
        super().__init__(["head_stereo_left", "head_depth"] + (["head_d435_raw", "head_d435_depth"] if crus else []))
        self.serial, self.enquadramento, self.crus = serial, enquadramento, crus
        self.intrinsecos = None
        threading.Thread(target=self._laco, daemon=True, name="cabeca_rs_zed").start()

    def _laco(self):
        while True:
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(self.serial)
            modos = getattr(self, "modos", None) or list(MODOS_D435)
            self.modos, (cw, ch), ligou = modos, modos[0], False
            cfg.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, FPS)
            cfg.enable_stream(rs.stream.depth, cw, ch, rs.format.z16, FPS)
            try:
                prof = pipe.start(cfg)
                ligou = True
                escala = prof.get_device().first_depth_sensor().get_depth_scale()
                for s_ in prof.get_device().query_sensors():
                    if s_.supports(rs.option.auto_exposure_priority):
                        s_.set_option(rs.option.auto_exposure_priority, 0)
                alinha = rs.align(rs.stream.color)
                ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                ei = 640.0 / float(ci.width)
                self.intrinsecos = {"largura": 640, "altura": 360, "fx": ci.fx * ei, "fy": ci.fy * ei, "cx": ci.ppx * ei,
                                    "cy": ci.ppy * ei, "distorcao": list(ci.coeffs), "modelo": str(ci.model)}
                self.estado = "ok"
                print(f"[cabeça D435i como ZED] {self.serial} ok (cor+profundidade {cw}x{ch} -> quadro da ZED, "
                      f"enquadramento {self.enquadramento})", flush=True)
                while True:
                    fs = alinha.process(pipe.wait_for_frames(timeout_ms=2000))
                    c, d = fs.get_color_frame(), fs.get_depth_frame()
                    if not c or not d:
                        continue
                    cor = np.asanyarray(c.get_data())
                    # 12/11: a profundidade é reduzida para 640x360 ANTES das contas (vizinho mais próximo, o mesmo
                    # de antes): 1/4 dos pixels em ponto flutuante. A thread da cabeça só dava ~11 quadros/s.
                    d16 = cv2.resize(np.asanyarray(d.get_data()), (640, 360), interpolation=cv2.INTER_NEAREST)
                    q = dict(head_stereo_left=no_quadro_da_zed(cor, cv2.INTER_AREA, self.enquadramento),
                             head_depth=colore_prof_mm(no_quadro_da_zed(d16, cv2.INTER_NEAREST, self.enquadramento), escala))
                    if self.crus:
                        q["head_d435_raw"] = cv2.resize(cor, (640, 360), interpolation=cv2.INTER_AREA)
                        mm = d16.astype(np.float32) * (escala * 1000.0)
                        q["head_d435_depth"] = np.clip(mm, 0, 65535).astype(np.uint16)
                    self.poe(**q)
            except Exception as e:  # noqa: BLE001
                if not ligou and len(self.modos) > 1:
                    print(f"[cabeça D435i como ZED] modo {cw}x{ch} recusado ({e}): tento {self.modos[1]}", flush=True)
                    self.modos = self.modos[1:]
                if self.estado != f"erro: {e}":
                    print(f"[cabeça D435i como ZED] {self.serial}: {e} — tento de novo em 3 s", flush=True)
                self.estado = f"erro: {e}"
                try:
                    pipe.stop()
                except Exception:
                    pass
                time.sleep(3)


def acha_zed():
    for p in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            if open(os.path.join(p, "name")).read().strip().startswith("ZED") and \
                    int(open(os.path.join(p, "index")).read()) == 0:
                return "/dev/" + os.path.basename(p)
        except Exception:
            pass
    return None


def degrau(img):
    """Razão entre o maior salto de intensidade entre duas LINHAS vizinhas e a mediana dos saltos.
    Quadro corrompido (buffer UVC incompleto) tem uma costura horizontal: ~14; quadro normal: ~3."""
    # reduz só a LARGURA: reduzir a altura apaga a costura
    g = cv2.cvtColor(cv2.resize(img, (img.shape[1] // 4, img.shape[0]), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_RGB2GRAY).astype(np.int16)
    rd = np.abs(np.diff(g, axis=0)).mean(axis=1)
    return float(rd.max() / (np.median(rd) + 1e-3))


class Zed(Fonte):
    """ZED como webcam UVC: olho esquerdo | olho direito lado a lado, YUYV."""

    def __init__(self, invertida=False, modo="vga", enquadramento="4x3", imagem=None):
        super().__init__(["head_stereo_left", "head_stereo_right"])
        self.imagem = {k: v for k, v in (imagem or {}).items() if v is not None}   # controles UVC (v4l2)
        self.enquadra = largo_4x3 if enquadramento == "largo" else para_4x3
        self.invertida = invertida
        self.w, self.h = MODOS_ZED[modo]
        self.descartados = 0
        threading.Thread(target=self._laco, daemon=True, name="zed").start()

    def _laco(self):
        while True:
            dev = acha_zed()
            if dev is None:
                if self.estado != "sem ZED":
                    print("[zed] nenhuma ZED no USB — procuro de novo a cada 3 s", flush=True)
                self.estado = "sem ZED"
                time.sleep(3)
                continue
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ok, f = cap.read()
            if not ok or f.shape[1] != self.w:
                print(f"[zed] {dev} não entregou {self.w}x{self.h} ({None if not ok else f.shape}) — tento de novo",
                      flush=True)
                cap.release()
                time.sleep(3)
                continue
            self.estado = "ok"
            print(f"[zed] {dev} ok: {self.w}x{self.h} -> dois olhos 640x480 (recorte 4:3, cru)", flush=True)
            if self.imagem:   # 27/10: contraste/saturação/nitidez/gama FIXOS (a cada abertura: vale após reconectar)
                import subprocess
                ctl = ",".join(f"{k}={v}" for k, v in self.imagem.items())
                r = subprocess.run(["v4l2-ctl", "-d", dev, "-c", ctl], capture_output=True, text=True)
                print(f"[zed] imagem: {ctl}" + (f" (erro: {r.stderr.strip()})" if r.returncode else ""), flush=True)
            falhas, seguidos, bom = 0, 0, None
            meio = self.w // 2
            while falhas < 30:
                ok, f = cap.read()
                if not ok:
                    falhas += 1
                    continue
                falhas = 0
                rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                # Descarta quadro corrompido: costura horizontal forte E diferente do último quadro bom.
                # No máximo 5 seguidos, para uma mudança de cena de verdade nunca congelar a imagem.
                if bom is not None and seguidos < 5 and degrau(rgb) > 6.0 and \
                        np.abs(rgb[::8, ::8].astype(np.int16) - bom[::8, ::8]).mean() > 8:
                    self.descartados += 1
                    seguidos += 1
                    continue
                seguidos, bom = 0, rgb
                if self.invertida:
                    rgb = cv2.rotate(rgb, cv2.ROTATE_180)   # olhos de pé E trocados de lado
                self.poe(head_stereo_left=self.enquadra(rgb[:, :meio]), head_stereo_right=self.enquadra(rgb[:, meio:]))
            print("[zed] parou de entregar quadros — reabrindo", flush=True)
            self.estado = "reabrindo"
            cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--porta", type=int, default=5555)
    ap.add_argument("--sem-zed", action="store_true")
    ap.add_argument("--sem-punhos", action="store_true")
    ap.add_argument("--sem-cabeca-realsense", action="store_true")
    ap.add_argument("--cabeca-realsense-como-zed", action="store_true",
                    help="05/11: a D435i da cabeça publica head_stereo_left (no enquadramento da ZED largo) + head_depth "
                         "medida; implica --sem-zed e sem a head_camera")
    ap.add_argument("--cabeca-realsense-crus", action="store_true",
                    help="05/11: também head_d435_raw (cor crua 640x360) e head_d435_depth (mm, PNG) para o SLAM")
    ap.add_argument("--cabeca-realsense-enquadramento", choices=["escala", "largo"], default="escala",
                    help="escala = mesmo tamanho de objeto da ZED (borda preta); largo = largura inteira")
    ap.add_argument("--zed-modo", choices=list(MODOS_ZED), default="vga",
                    help="vga = 1344x376 (padrão, poucos quadros corrompidos); hd = 2560x720")
    ap.add_argument("--zed-enquadramento", choices=["4x3", "largo"], default="4x3",
                    help="4x3 = recorte central (~73°); largo = olho inteiro (~90°) com faixas pretas (mais perto "
                         "dos ~100° da câmera do dataset)")
    # 27/10: controles da ZED (UVC). Padrão da câmera: contraste/saturação/brilho 4 (0-8), nitidez 0 (0-8),
    # gama 100. Sem o argumento, não mexe. ATENÇÃO: os datasets até 27/10 foram gravados com 4/4/0/100.
    ap.add_argument("--zed-contraste", type=int, default=None)
    ap.add_argument("--zed-saturacao", type=int, default=None)
    ap.add_argument("--zed-nitidez", type=int, default=None)
    ap.add_argument("--zed-gama", type=int, default=None)
    ap.add_argument("--zed-brilho", type=int, default=None)
    ap.add_argument("--zed-invertida", action="store_true",
                    help="ZED montada de cabeça para baixo: gira 180° e troca os olhos")
    ap.add_argument("--punho-esq", default=SERIAL_PUNHO_ESQ)
    ap.add_argument("--punho-dir", default=SERIAL_PUNHO_DIR)
    ap.add_argument("--punho-dir-invertido", action="store_true",
                    help="câmera do punho direito montada de cabeça para baixo: gira 180°")
    ap.add_argument("--punho-esq-invertido", action="store_true")
    ap.add_argument("--panoramica", nargs="?", const=SERIAL_PANORAMICA, default=None,
                    help="liga a D435i de cima da cabeça (head_panoramica, 960x540); série opcional")
    a = ap.parse_args()

    fontes = []
    if a.cabeca_realsense_como_zed:
        a.sem_zed, a.sem_cabeca_realsense = True, True
        fontes.append(CabecaRealSenseComoZed(SERIAL_CABECA, a.cabeca_realsense_enquadramento, a.cabeca_realsense_crus))
    if not a.sem_cabeca_realsense:
        fontes.append(RealSense("head_camera", SERIAL_CABECA))
    if not a.sem_zed:
        fontes.append(Zed(a.zed_invertida, a.zed_modo, a.zed_enquadramento,
                          {"contrast": a.zed_contraste, "saturation": a.zed_saturacao, "sharpness": a.zed_nitidez,
                           "gamma": a.zed_gama, "brightness": a.zed_brilho}))
    if not a.sem_punhos:
        fontes += [RealSense("wrist_left", a.punho_esq, a.punho_esq_invertido),
                   RealSense("wrist_right", a.punho_dir, a.punho_dir_invertido)]

    if a.panoramica:
        fontes.append(Panoramica(a.panoramica))

    inicio = time.time()
    config = {"punho_dir_invertido": a.punho_dir_invertido, "punho_esq_invertido": a.punho_esq_invertido,
              "zed_modo": a.zed_modo, "zed_enquadramento": a.zed_enquadramento, "zed_invertida": a.zed_invertida, "zed": not a.sem_zed, "punhos": not a.sem_punhos,
              "cabeca_realsense": not a.sem_cabeca_realsense, "resolucao": f"{W}x{H}@{FPS}",
              "cabeca_realsense_como_zed": a.cabeca_realsense_como_zed,
              "cabeca_realsense_enquadramento": a.cabeca_realsense_enquadramento,
              "cabeca_realsense_crus": a.cabeca_realsense_crus, "panoramica": a.panoramica}
    print(f"[câmeras WLA] versão {VERSAO} | {config}", flush=True)
    server = SensorServer()
    server.start_server(port=a.porta)

    def envia_quieto(dados):
        """O send_message do SensorServer imprime a cada 100 mensagens (a cada 3 s aqui): poluía o init."""
        try:
            server.socket.send_multipart([json.dumps(dados).encode("utf-8")], flags=zmq.NOBLOCK)
        except zmq.Again:
            pass
    print(f"[câmeras WLA] publicando na {a.porta} a {FPS} Hz: "
          f"{', '.join(n for f in fontes for n in f.nomes)}", flush=True)
    periodo, ult_log = 1.0 / FPS, time.time()
    enviados = {}
    while True:
        t0 = time.time()
        imagens, tempos = {}, {}
        for f in fontes:
            q, t = f.pega_cod()
            if q and t0 - t < 1.0:          # quadro velho (câmera caiu) não vai
                for k, v in q.items():
                    imagens[k] = v
                    tempos[k] = t
                    enviados[k] = enviados.get(k, 0) + 1
        intr = {type(f).__name__: f.intrinsecos for f in fontes if getattr(f, "intrinsecos", None)}
        status = {"versao": VERSAO, "iniciado": inicio, "config": config, "intrinsecos": intr,
                  "cameras": {type(f).__name__ + ":" + "+".join(f.nomes):
                              f.estado + (f" ({f.descartados} quadros corrompidos descartados)"
                                          if isinstance(f, Zed) else "") for f in fontes}}
        envia_quieto({"images": imagens, "timestamps": tempos, "servidor": status})
        if t0 - ult_log > 60:
            print("[câmeras WLA] último minuto: " + ", ".join(f"{k} {v / (t0 - ult_log):.0f} fps"
                                                           for k, v in sorted(enviados.items())), flush=True)
            enviados, ult_log = {}, t0
        time.sleep(max(0.0, periodo - (time.time() - t0)))


if __name__ == "__main__":
    main()
