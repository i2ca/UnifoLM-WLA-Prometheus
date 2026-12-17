#!/usr/bin/env python
"""
Servidor do UnifoLM-WLA para o G1 com mão Dex3 (fig6d) — extensão do servidor oficial.

O `action_server_wbc_msgpack_unitree` oficial só serve a garra Dex1 (a própria doc da Unitree diz: para
mão de dedos é preciso acrescentar left/right_fig6d à máscara e ao protocolo). Esta subclasse faz
exatamente isso para o modelo afinado com o dataset do Prometheus (converte_dataset_dex3_wla.py):

  máscara da ação:  pose das mãos + left/right_fig6d (NÃO a garra) + cintura + andar/altura + pernas
  obs a mais:       observation.state.left_fig6d / right_fig6d   (6, 0..1 — ver o conversor)
  ação a mais:      action.left_fig6d / right_fig6d               (1, T, 6), 0..1
  (as chaves de garra do protocolo oficial deixam de ser exigidas na observação)

Mesmo protocolo websocket/msgpack do oficial; o roda_wla_real.py detecta pelo metadata.

    cd ~/DEV/unifolm-wla && ~/miniforge3/envs/wla/bin/python \\
        ~/DEV/UnifoLM-WLA-Prometheus/lerobot-ext/wla/servidor_wla_dex3.py \\
        --ckpt_path playground/Pretrained_models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors \\
        --lora_run playground/Checkpoints/lora_prometheus_dex3_maca_x_preto --lora_passo 8000 --port 8601

Com --lora_run, --ckpt_path é o modelo BASE: o LoRA é injetado com a config do treino e os pesos afinados
(o checkpoint completo ou o delta) são carregados por cima — o repositório não tem carregador de LoRA para
inferência (o from_pretrained no checkpoint afinado perde as chaves base_layer/lora_).
"""
import argparse
from pathlib import Path
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "model_server"))
from model_server import action_server_wbc_msgpack_unitree as srv  # noqa: E402
from unifolm_wla.dataloader.multi_source_dataset import action_mapping as AM  # noqa: E402
from unifolm_wla.dataloader.multi_source_dataset.action_mapping import SLICES  # noqa: E402
# STATE_DIM/STATE_SLICES lidos de AM NA HORA: com o v9 (tato) o tato_v9.instala() troca para 78 posições

PARTES_ACAO = ["left_xyz_rotvec", "left_fig6d", "right_xyz_rotvec", "right_fig6d", "waist_joint",
               "base_vx_vy", "base_vw", "height", "left_leg_joint", "right_leg_joint"]
CHAVES_EXTRA = ["observation.state.left_fig6d", "observation.state.right_fig6d",
                "action.left_fig6d", "action.right_fig6d"]
CHAVES_TATO = ["observation.state.left_pressure", "observation.state.right_pressure"]
TATO = [False]   # 05/11: liga quando o checkpoint tem o projetor de estado de 156 entradas (v9)


def borra_barras(img, limiar=12, minimo=6):
    """09/11: a D435i (16:9) chega centrada no quadro 640x480 da ZED com FAIXAS PRETAS em cima e embaixo, que o
    modelo nunca viu no treino (e a borda dura puxava atenção). Preenche as faixas com a continuação BORRADA da imagem
    (mesma escala da cena, sem borda). Linhas inteiras quase pretas nas pontas = faixa; sem faixa, devolve igual."""
    import cv2
    escura = img.max(axis=(1, 2)) < limiar
    h = img.shape[0]
    cima = int(np.argmin(escura)) if escura[0] else 0
    baixo = int(np.argmin(escura[::-1])) if escura[-1] else 0
    if (cima < minimo and baixo < minimo) or cima + baixo >= h - 16:
        return img
    cima, baixo = cima + 2 * (cima > 0), baixo + 2 * (baixo > 0)   # a emenda do JPEG perto da faixa vem escura
    meio = img[cima:h - baixo]
    cheia = cv2.copyMakeBorder(meio, cima, baixo, 0, 0, cv2.BORDER_REFLECT_101)
    borrada = cv2.GaussianBlur(cheia, (0, 0), 25)
    out = borrada.copy()
    out[cima:h - baixo] = meio
    # emenda suave de 12 px entre a imagem e a faixa borrada
    for faixa, idx in ((cima, range(cima, min(cima + 12, h - baixo))), (baixo, range(h - baixo - 1, max(h - baixo - 13, cima), -1))):
        if faixa:
            for k, y in enumerate(idx):
                a = (k + 1) / 13.0
                out[y] = (a * meio[y - cima] + (1 - a) * borrada[y]).astype(img.dtype)
    return out


def mascara_dex3() -> np.ndarray:
    m = np.zeros(SLICES["right_leg_joint"].stop, dtype=bool)
    for k in PARTES_ACAO:
        m[SLICES[k]] = True
    return m


class ServidorDex3(srv.ActionServerWBCMsgpack):
    def __init__(self, args):
        super().__init__(args)
        self._action_mask = mascara_dex3()
        # 21/10: run treinado com FRASES DESCRITIVAS (trainer.v2.frases) — a cabine manda "Pick up the white mug."
        # e o modelo recebe a frase do treino ("... from the side with the right hand upright.")
        self._frases = {}
        if getattr(args, "lora_run", None):
            sys.path.insert(0, str(Path(__file__).resolve().parent / "treino"))
            from wla_v2 import frases_do_run
            self._frases = frases_do_run(args.lora_run)
            for k, v in self._frases.items():
                print(f"🗣️  frase: {k!r} -> {v!r}", flush=True)
        # 16/11: runs NEUTROS (v12n/v13n) treinaram SÓ com a frase neutra: qualquer frase da cabine vira ela
        self._neutra = None
        if getattr(args, "lora_run", None) and Path(args.lora_run).name.endswith(("v12n", "v13n")):
            self._neutra = "Follow the command of the high-level controller."
            print(f"🗣️  run NEUTRO: toda instrução vira {self._neutra!r}", flush=True)

        # 28/10 (v7): PROFUNDIDADE ao vivo + câmeras pelo NOME. O run treinou com head_depth? Então calcula a
        # profundidade híbrida (Depth Anything + estéreo da ZED) do head_stereo_left + head_stereo_right que o
        # executor manda. Os papéis seguem a ordem do treino e câmera que não chegou fica de fora (como no treino com
        # câmeras desligadas) — antes eram rotulados pela ORDEM (WBC_IMAGE_ROLES[:n]).
        self._prof = None
        self._args = args
        modo = getattr(args, "profundidade", "auto")
        usa = modo == "sim" or (modo == "auto" and getattr(args, "lora_run", None) and any(
            "head_depth" in (Path(args.lora_run) / f).read_text() for f in ("config.full.yaml", "config.yaml")
            if (Path(args.lora_run) / f).exists()))
        # 09/11: com a D435i a profundidade chega MEDIDA (head_depth) e vai direto; o Depth Anything + estéreo da ZED
        # só é carregado se um dia faltar o head_depth e vier o par estéreo (antes carregava sempre, e sem internet
        # derrubava o servidor)
        self._usa_prof = bool(usa)
        if usa:
            print("🌊 profundidade: head_depth da câmera (D435i); Depth Anything só se faltar", flush=True)
        # 03/11: ATENÇÃO AO VIVO para a cabine do robô (http://<pgx>:8602/atencao.json)
        self._atn = None
        if getattr(args, "atencao", 0):
            from atencao_ao_vivo import AtencaoAoVivo
            self._atn = AtencaoAoVivo(self.model, getattr(args, "atencao_porta", 8602),
                                      getattr(args, "passos_fluxo", 4))

    def get_action(self, obs):
        if self._atn is None:
            return super().get_action(obs)
        self._atn.inicia()
        try:
            return super().get_action(obs)
        finally:
            self._atn.fecha(str(obs.get("instruction", "") or ""))
            self._mede_tato(obs)

    def _mede_tato(self, obs):
        """09/11 (v9): O MODELO USA O TATO? A cada --tato-sens-s, a mesma consulta duas vezes com o MESMO ruído: com a
        pressão de verdade e com a pressão zerada (como a mão solta). A diferença na ação (posição da mão em cm, dedos
        em 0..1) vai para a cabine junto com a atenção. Sem contato a pressão já é ~0 e a diferença sai ~0."""
        import time as _t
        import torch
        per = float(getattr(self._args, "tato_sens_s", 10.0) or 0)
        if not TATO[0] or per <= 0 or _t.time() - getattr(self, "_t_sens", 0.0) < per:
            if getattr(self, "_sens", None):
                self._atn.ultima = {**self._atn.ultima, "tato_sens": self._sens}
            return
        self._t_sens = t0 = _t.time()
        try:
            prep = self._build_example(obs)
            ex, chave = prep["example"], prep["unnorm_key"]
            sem = dict(ex, state=ex["state"].copy())
            pres = {}
            for lado in ("left", "right"):
                sl = AM.STATE_SLICES[f"{lado}_pressure"]
                pres[lado] = float(np.sum(prep["state_unnorm"][sl]))   # já /ESCALA e cortado
                sem["state"][sl] = 0.0                                # normalização da pressão: offset 0, escala 1
            acoes = []
            for e in (ex, sem):
                torch.manual_seed(1234)
                with torch.no_grad():
                    out = self.model.predict_action(examples=[e])
                acoes.append(self._encode_action(out["normalized_actions"][0], chave, prep["state_unnorm"]))
            a, b = acoes
            mao = {l: round(float(np.linalg.norm(a[f"action.{l}_ee_rpy"][0][:, :3] - b[f"action.{l}_ee_rpy"][0][:, :3],
                                                 axis=-1).mean() * 100), 2) for l in ("left", "right")}
            dedos = {l: round(float(np.abs(a[f"action.{l}_fig6d"][0] - b[f"action.{l}_fig6d"][0]).mean()), 3)
                     for l in ("left", "right")}
            self._sens = {"t": _t.time(), "mao_cm": mao, "dedos": dedos, "ms": int((_t.time() - t0) * 1000),
                          "pressao": {l: round(v, 2) for l, v in pres.items()}}
        except Exception as e:  # noqa: BLE001  (a medida nunca derruba a ação)
            self._sens = {"t": _t.time(), "erro": repr(e)[:200]}
        self._atn.ultima = {**self._atn.ultima, "tato_sens": self._sens}

    # chave do executor -> papel do treino, na ORDEM do treino (dados_prometheus_v7.yaml: image_roles)
    PAPEIS = [("observation.images.cam_left_high", "head_left"), ("__profundidade__", "head_depth"),
              ("observation.images.cam_left_wrist", "cam_wrist_left"),
              ("observation.images.cam_right_wrist", "cam_wrist_right")]

    def _grava_prof(self, esq_rgb, prof_rgb, Z):
        """29/10: a cada --grava-prof-s, salva câmera | profundidade lado a lado em ~/profundidade_ao_vivo (as 60
        últimas) + a escala do estéreo, para comparar com a profundidade do treino (offline)."""
        import time
        iv = float(getattr(self._args, "grava_prof_s", 0) or 0)
        if iv <= 0 or time.time() - getattr(self, "_prof_t", 0) < iv:
            return
        self._prof_t = time.time()
        try:
            import cv2
            import numpy as np
            pasta = Path.home() / "profundidade_ao_vivo"
            pasta.mkdir(exist_ok=True)
            nome = time.strftime("%H%M%S")
            cv2.imwrite(str(pasta / f"{nome}.jpg"), cv2.cvtColor(np.hstack([esq_rgb, prof_rgb]), cv2.COLOR_RGB2BGR))
            ok = np.isfinite(Z)
            info = {"t": nome, "escala_estereo": self._prof.st, "sem_estereo": self._prof.n_sem_estereo,
                    "Z_mediana_m": float(np.nanmedian(Z)) if ok.any() else None, "cobertura": float(ok.mean())}
            with open(pasta / "info.jsonl", "a") as f:
                f.write(__import__("json").dumps(info, default=float) + "\n")
            for velho in sorted(pasta.glob("*.jpg"))[:-60]:
                velho.unlink()
        except Exception as e:  # noqa: BLE001
            print(f"🌊 não gravei a profundidade: {e}", flush=True)

    def _imagens_por_nome(self, obs):
        import cv2
        imgs, papeis = [], []
        for chave, papel in self.PAPEIS:
            if chave == "__profundidade__" and self._usa_prof and "observation.images.head_depth" in obs:
                # 05/11: profundidade MEDIDA pela D435i (cameras_wla_server --cabeca-realsense-como-zed), já no
                # formato do treino -- usa direto, sem o estéreo da ZED
                img = srv._last_frame(obs["observation.images.head_depth"])
            elif chave == "__profundidade__":
                if not self._usa_prof or "observation.images.head_stereo_right" not in obs:
                    continue
                if self._prof is None:
                    sys.path.insert(0, str(Path(__file__).resolve().parent / "zed"))
                    from profundidade_hibrida import ProfundidadeHibrida
                    self._prof = ProfundidadeHibrida(dispositivo="cuda")
                    print("🌊 sem head_depth: profundidade pelo Depth Anything V2 + estéreo da ZED", flush=True)
                esq = cv2.cvtColor(srv._last_frame(obs["observation.images.cam_left_high"]), cv2.COLOR_BGR2RGB)
                dir_ = cv2.cvtColor(srv._last_frame(obs["observation.images.head_stereo_right"]), cv2.COLOR_BGR2RGB)
                if esq.shape[:2] != (480, 640) or dir_.shape[:2] != (480, 640):
                    continue   # a profundidade é calculada na grade 640x480 da ZED ("largo")
                from profundidade_hibrida import colore
                Z = self._prof.lote([(esq, dir_)])[0]
                if self._atn is not None:   # 03/11: nuvem de pontos da cabine (1 a cada 8 pixels, com a cor)
                    self._atn.prof = (__import__("time").time(), Z[::8, ::8].copy(), esq[::8, ::8].copy())
                rgb = colore(Z)
                img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                self._grava_prof(esq, rgb, Z)
            else:
                if chave not in obs:
                    continue
                img = srv._last_frame(obs[chave])
                if chave == "observation.images.cam_left_high" and getattr(self._args, "barras", "borrar") == "borrar":
                    img = borra_barras(img)
            if self._image_size is not None:
                h, w = self._image_size
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            papeis.append(papel)
        return imgs, papeis

    def _build_example(self, obs):
        ex = super()._build_example(obs)
        e = ex["example"]
        if self._usa_prof:
            e["image"], e["image_roles"] = self._imagens_por_nome(obs)
        if self._frases:
            # 28/10: CORRIGIDO — antes gravava ex["lang"] (o dicionário de fora) e o modelo recebia a frase da cabine
            # sem trocar ("Pick up the white mug."), não a descritiva do treino
            t = (e.get("lang") or "").strip()
            e["lang"] = self._frases.get(t, t)
        if self._neutra and (e.get("lang") or "").strip():
            e["lang"] = self._neutra
        return ex

    @property
    def metadata(self):
        md = dict(super().metadata)
        md["env"] = "unifolm_wla_unitree_dex3_fig6d"
        md["data_keys"] = [k for k in md["data_keys"] if "gripper" not in k] + CHAVES_EXTRA
        md["maos"] = "dex3_fig6d"
        if TATO[0]:
            md["data_keys"] += CHAVES_TATO
            md["tato"] = True
        return md

    def _build_state_unnorm(self, obs):
        STATE_SLICES = AM.STATE_SLICES
        state = np.zeros(AM.STATE_DIM, dtype=np.float32)
        mask = np.zeros(AM.STATE_DIM, dtype=bool)

        def poe(chave_obs, fatia, n):
            v = srv._last_frame(obs[chave_obs]).astype(np.float32).ravel()[:n]
            state[STATE_SLICES[fatia]] = v
            mask[STATE_SLICES[fatia]] = True

        poe("observation.state.left_ee_6d", "left_xyz_rot6d", 9)
        poe("observation.state.right_ee_6d", "right_xyz_rot6d", 9)
        poe("observation.state.left_fig6d", "left_fig6d", 6)
        poe("observation.state.right_fig6d", "right_fig6d", 6)
        lower = srv._last_frame(obs["observation.state.lower_body"]).astype(np.float32).ravel()
        for fatia, (a, b) in (("left_leg_joint", (0, 6)), ("right_leg_joint", (6, 12)), ("waist_joint", (12, 15))):
            state[STATE_SLICES[fatia]] = lower[a:b]
            mask[STATE_SLICES[fatia]] = True
        if TATO[0]:   # a mesma conta do treino (tato_v9.map_state): kPa acima do repouso / ESCALA, cortado no TETO
            import tato_v9
            for lado in ("left", "right"):
                chave = f"observation.state.{lado}_pressure"
                if chave not in obs:
                    continue   # cliente sem tato: a máscara fica falsa, como num dataset sem pressão
                v = srv._last_frame(obs[chave]).astype(np.float32).ravel()[:tato_v9.N_ALMOFADAS]
                sl = STATE_SLICES[f"{lado}_pressure"]
                state[sl.start:sl.start + len(v)] = np.clip(v / tato_v9.ESCALA, 0.0, tato_v9.TETO)
                mask[sl] = True
        return state, mask

    def _encode_action(self, pred_norm, unnorm_key, state_unnorm):
        out = super()._encode_action(pred_norm, unnorm_key, state_unnorm)
        norm = self._norm_arrays[unnorm_key]
        unnorm = (pred_norm * norm["action_scale"] + norm["action_offset"]).astype(np.float32)
        for lado in ("left", "right"):
            out[f"action.{lado}_fig6d"] = np.clip(unnorm[:, SLICES[f"{lado}_fig6d"]], 0.0, 1.0)[None]
            out.pop(f"action.{lado}_gripper", None)
        return out


def aplica_lora(m, lora_cfg):
    """Injeta o LoRA do treino no DiT e/ou no VLM. Aceita target_modules como LISTA (nomes, o oficial) ou STRING
    (regex do peft — o co-treino de 03/10 põe LoRA nas camadas de linguagem do VLM com regex)."""
    from peft import LoraConfig, inject_adapter_in_model
    if not lora_cfg or not lora_cfg.get("enabled", False):
        return m
    for nome, alvo in (("qwen_vl_interface", lambda: m.qwen_vl_interface.model), ("action_model", lambda: m.action_model.model)):
        sub = lora_cfg.get(nome) or {}
        if not sub.get("enabled", False):
            continue
        tm = sub.get("target_modules", [])
        inject_adapter_in_model(LoraConfig(r=sub.get("r", 16), lora_alpha=sub.get("lora_alpha", 32),
                                           lora_dropout=sub.get("lora_dropout", 0.05), bias=sub.get("bias", "none"),
                                           target_modules=tm if isinstance(tm, str) else list(tm)), alvo())
    return m


def instala_carregador_lora(run, passo):
    """Troca o from_pretrained que o servidor oficial chama por: base -> LoRA -> pesos afinados -> normalização."""
    from pathlib import Path

    import json
    import yaml
    from safetensors.torch import load_file
    from unifolm_wla.training.trainer_utils.trainer_tools import TrainerUtils

    run = Path(run)
    ck = run / "checkpoints"
    fino = next((p for p in (ck / f"steps_{passo}_model.safetensors", ck / f"steps_{passo}_delta.safetensors")
                 if p.exists()), None)
    if fino is None:
        sys.exit(f"sem steps_{passo}_model/_delta.safetensors em {ck}")
    original = srv.baseframework.from_pretrained
    # 05/11 (v9): projetor de estado com 156 entradas = estado de 78 com o TATO -> instala o layout antes de tudo
    from safetensors import safe_open
    with safe_open(str(fino), "pt") as f:
        chave = "qwen_vl_interface.model.robot_state_projector.net.0.weight"
        TATO[0] = chave in f.keys() and f.get_slice(chave).get_shape()[1] == 156
    if TATO[0]:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "treino"))
        import tato_v9
        tato_v9.instala()

    def carrega(base_ckpt, *args, **kw):
        m = original(base_ckpt, *args, **kw)
        if TATO[0]:
            import tato_v9
            tato_v9.expande_projetor(m, 1.0)   # aleatório; os pesos do checkpoint sobrescrevem logo abaixo
        # config.full.yaml (o completo): no co-treino o config.yaml saiu resumido, sem os target_modules
        cfg_run = run / "config.full.yaml" if (run / "config.full.yaml").exists() else run / "config.yaml"
        aplica_lora(m, yaml.safe_load(open(cfg_run))["trainer"]["lora"])
        falta, sobra = m.load_state_dict(load_file(str(fino)), strict=False)
        if sobra:
            sys.exit(f"chaves do checkpoint que o modelo não tem: {sobra[:5]}")
        if falta and "delta" not in fino.name:
            sys.exit(f"o modelo ficou sem {len(falta)} tensores: {falta[:5]}")
        m.norm_stats = json.load(open(run / "dataset_statistics.json"))
        print(f"LoRA carregado: {fino} | normalização {list(m.norm_stats)}", flush=True)
        return m

    srv.baseframework.from_pretrained = carrega


def instala_amostragem(passos, amostras, escala_ruido, semente=-1):
    """MENOS RUÍDO NA AÇÃO (03/10): o DiT gera cada trecho por flow matching partindo de ruído aleatório, em 4 passos.
    Com o modelo ainda aprendendo, trechos seguidos discordam e a mão "desvia" do lugar. Aqui:
      passos       mais passos de integração do fluxo (trajetória mais limpa);
      amostras     K trechos com ruídos diferentes no MESMO lote e a MÉDIA deles (corta a variância);
      escala_ruido ruído inicial menor (<1 = mais perto da trajetória mais provável)."""
    import threading
    import torch
    from unifolm_wla.model.modules.action_model import MMDiT_ActionHeader as mh
    orig = mh.MMDiTFlowmatchingActionHead.predict_action
    trava = threading.Lock()

    def predict_action(self, vl_embs, state=None, action_mask=None, encoder_attention_mask=None, body_type_ids=None):
        if passos:
            self.num_inference_timesteps = passos
        K = max(1, amostras)
        rep = (lambda x: None if x is None else x.repeat_interleave(K, 0)) if K > 1 else (lambda x: x)
        with trava:
            randn = torch.randn
            if semente >= 0:   # 03/12: o MESMO ruído em toda consulta (sem sortear plano novo a cada 0,8 s)
                torch.manual_seed(semente)
                torch.cuda.manual_seed_all(semente)
            if escala_ruido != 1.0:
                mh.torch.randn = lambda *a, **k: randn(*a, **k) * escala_ruido
            try:
                out = orig(self, rep(vl_embs), state=rep(state), action_mask=rep(action_mask),
                           encoder_attention_mask=rep(encoder_attention_mask), body_type_ids=rep(body_type_ids))
            finally:
                mh.torch.randn = randn
        if K > 1:
            out = out.view(vl_embs.shape[0], K, *out.shape[1:]).mean(dim=1)
        return out

    mh.MMDiTFlowmatchingActionHead.predict_action = predict_action
    print(f"amostragem: {passos or 'padrão'} passos de fluxo | média de {max(1, amostras)} trechos | "
          f"ruído inicial x{escala_ruido} | semente {'fixa ' + str(semente) if semente >= 0 else 'sorteada'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--instruction", default="")
    p.add_argument("--unnorm_key", default="Prometheus_G1_Dex3")
    p.add_argument("--use_bf16", action="store_true", default=True)
    p.add_argument("--image_size", type=int, nargs=2, default=[336, 448],
                   help="tamanho que o VLM recebe; 03/10: era 320x448, mas o treino (configs de dados) usa 336x448")
    # Latência medida na PGX (03/10): fluxo 4 x 1 amostra = 660 ms | 4 x 4 = 1390 ms | 6 x 2 = 1305 ms | 10 x 4 = 3200 ms.
    # O trecho dura 1,5 s: acima de ~1,1 s ele chega tarde. Padrão: 4 passos, média de 2, ruído x0,6.
    p.add_argument("--passos-fluxo", type=int, default=4, help="passos do flow matching do DiT (o treino usa 4)")
    p.add_argument("--amostras", type=int, default=2, help="trechos sorteados por consulta; a ação é a média")
    p.add_argument("--escala-ruido", type=float, default=0.6, help="escala do ruído inicial (1 = o original)")
    p.add_argument("--semente-fixa", type=int, default=-1,
                   help="03/12: >= 0 = mesma semente do ruído em toda consulta (quadros parecidos -> o mesmo plano; "
                        "o v15 alternava fechar/avançar a cada consulta perto da caneca). -1 = sorteia")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8601)
    p.add_argument("--debug_save_dir", default=None)
    p.add_argument("--lora_run", default=None, help="pasta do treino LoRA (config.yaml, dataset_statistics.json)")
    p.add_argument("--lora_passo", type=int, default=8000)
    p.add_argument("--profundidade", choices=["auto", "sim", "nao"], default="auto",
                   help="head_depth ao vivo (auto = se o run treinou com head_depth); precisa do head_stereo_right")
    p.add_argument("--atencao", type=int, default=1, help="1 = calcula a atenção do DiT e serve em --atencao-porta")
    p.add_argument("--atencao-porta", type=int, default=8602)
    p.add_argument("--barras", choices=["borrar", "manter"], default="borrar",
                   help="faixas pretas da D435i na câmera da cabeça: borrar = continuação borrada da imagem (padrão)")
    p.add_argument("--tato-sens-s", type=float, default=10.0,
                   help="v9: a cada N s mede se o tato muda a ação (2 consultas a mais; 0 = não mede)")
    p.add_argument("--grava-prof-s", type=float, default=2.0,
                   help="a cada N s salva câmera|profundidade em ~/profundidade_ao_vivo (0 = não grava)")
    a = p.parse_args()
    if a.lora_run:
        instala_carregador_lora(a.lora_run, a.lora_passo)
    instala_amostragem(a.passos_fluxo, a.amostras, a.escala_ruido, a.semente_fixa)
    # WARNING: o servidor oficial tem um logging.info com 2 "%s" e 1 argumento, que quebra em INFO.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    s = ServidorDex3(a)
    if a.unnorm_key not in s._norm_arrays:
        sys.exit(f"normalização '{a.unnorm_key}' não está no checkpoint: {list(s._norm_arrays)}")
    print(f"servidor WLA Dex3 (fig6d) | normalização {a.unnorm_key} | ws://{a.host}:{a.port}", flush=True)
    s.run(a.host, a.port)


if __name__ == "__main__":
    main()
