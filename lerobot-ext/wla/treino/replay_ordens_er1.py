"""REPLAY DAS EXECUÇÕES QUE FALHARAM NO ROBÔ, AGORA COM O ER-1 DANDO A ORDEM DE CADA SEGUNDO (16/11/2026).
Para cada consulta gravada pelo roda_wla_real (--gravar), com as MESMAS imagens (cabeça + 2 punhos) e o MESMO estado
(ee medido, cintura/pernas), o WLA (servidor Dex3, em processo) responde a três instruções, com o MESMO ruído:
  frase       a frase que o robô recebeu (a do botão da cabine)
  ordem_er1   o ER-1 olha a cabeça + punho direito AGORA e diz: alvo, direção (1-2 palavras) e se já dá para fechar
              -> monta a ordem no formato do treino (rotula_wla_er1.ordem): "Move the right hand forward and left
              toward the white mug." / "Close the fingers to grasp the white mug."
  fechar      "Close the fingers to grasp the white mug." (forçado: o modelo fecha os dedos quando mandado?)
Log (jsonl, uma linha por consulta): o que o ER-1 respondeu e pediu, e para cada instrução: fim previsto da mão direita
(cm), deslocamento pedido (cm), yaw da cintura no fim, dedos direitos agora->fim (fig6d médio, 0 aberto .. 1 fechado),
e a ação GRAVADA no robô (para conferir que o replay reproduz).
Limites: sem profundidade (não foi gravada), dedos e pressão do estado = mão aberta e solta (fig6d não foi gravado).

    cd ~/DEV/unifolm-wla-lora && CUDA_VISIBLE_DEVICES=0 WLA_TATO=1 python .../replay_ordens_er1.py \\
        --runs /data/mrwlker/replay_robo/20261116_141229 /data/mrwlker/replay_robo/20261116_132844
"""
import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))           # servidor_wla_dex3
sys.path.insert(0, str(AQUI.parent / "er1"))   # treina_lora_er1 (ER1, responde)
sys.path.insert(0, str(AQUI.parent / "er1" / "v3"))
import ordens_v4  # noqa: E402

P_ALVO = ("You see a G1 humanoid robot's head camera (image 1) and its right wrist camera (image 2). "
          "Overall task: \"{tarefa}\". The right hand is {estado}. {pergunta} Answer with a short noun phrase only "
          "(e.g. \"the white mug\", \"the X mark\", \"the coffee dripper\", \"the rest pose\").")
Q_LIVRE = "Which object or place should the right hand go to now?"
Q_SEGURA = "Where should it carry what it holds?"
P_DIR = ("You see a G1 humanoid robot's head camera (image 1) and its right wrist camera (image 2). "
         "The right hand must reach {alvo}. In which direction should the right hand move during the next second? "
         "Robot frame: forward = away from the robot, left = the robot's left (image left in the head camera), up. "
         "Answer with one or two words from: forward, back, left, right, up, down; or \"none\" if it is already there.")
P_FECHA = ("You see a G1 humanoid robot's head camera (image 1) and its right wrist camera (image 2). "
           "Is the right hand already around {alvo}, close enough to close the fingers and grasp it now? "
           "Answer only yes or no.")
P_DENTRO = ("This is the camera on the back of a robot's right hand, looking along the fingers. "
            "Is {alvo} right between the open fingers, so that closing them now would grasp it? "
            "If it is only nearby, beside the hand or in the background, answer no. Answer only yes or no.")
FECHAR = "Close the fingers to grasp the white mug."
PALAVRAS = ("forward", "back", "left", "right", "up", "down")


def ordem(alvo, dirs, fecha, segura):
    """Igual ao rotula_wla_er1.ordem (o formato do treino do v13)."""
    alvo = alvo.strip().strip('".,').strip() or "the object"
    if not alvo.lower().startswith(("the ", "a ", "an ")):
        alvo = "the " + alvo
    if fecha and not segura:
        return f"Close the fingers to grasp {alvo}."
    if not dirs:
        return "Hold it still." if segura else f"Hold still near {alvo}."
    if "rest pose" in alvo:
        return f"Move the right hand {dirs} back to the rest pose."
    return f"Carry it {dirs} toward {alvo}." if segura else f"Move the right hand {dirs} toward {alvo}."


def dirs_de(txt):
    t = txt.lower()
    achadas = [w for w in PALAVRAS if f" {w}" in f" {t}" or t.startswith(w)]
    return " and ".join(achadas[:2])


def resumo(acao, ee, l0):
    m = acao["action.right_ee_rpy"][0]
    fim = m[-1, :3] * 100
    d = fim - ee[:3] * 100
    lb = acao.get("action.lower_body")
    yaw = float(lb[0][-1, 12]) if lb is not None else None
    f = acao.get("action.right_fig6d")
    dedos = [round(float(f[0][0].mean()), 3), round(float(f[0][-1].mean()), 3)] if f is not None else None
    return {"fim_cm": [round(float(v), 1) for v in fim], "delta_cm": [round(float(v), 1) for v in d],
            "dist_cm": round(float(np.linalg.norm(d)), 1), "yaw_fim": None if yaw is None else round(yaw, 3),
            "dedos_agora_fim": dedos}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--lora_run", default="playground/Checkpoints/prometheus_v13a")
    ap.add_argument("--lora_passo", type=int, default=15000)
    ap.add_argument("--unnorm_key", default="Prometheus_Cafe2")
    ap.add_argument("--ckpt_path", default="playground/Pretrained_models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors")
    ap.add_argument("--adaptador_er1", default="")
    ap.add_argument("--saida", default="/data/mrwlker/replay_robo/replay_ordens_er1.jsonl")
    ap.add_argument("--portao", type=int, default=1, help="1 = só fecha se o punho mostrar o alvo entre os dedos")
    ap.add_argument("--semente", type=int, default=1000, help="17/11: base do ruído (outra semente = medir o ruído do modelo)")
    ap.add_argument("--v4", type=int, default=0, help="1 = ER-1 v4 (ordem numa pergunta só, ordens_v4.py)")
    ap.add_argument("--cada", type=int, default=1, help="usa 1 consulta a cada N")
    a = ap.parse_args()

    import servidor_wla_dex3 as S
    S.instala_carregador_lora(a.lora_run, a.lora_passo)
    S.instala_amostragem(4, 1, 1.0)   # o mesmo do robô (sobe_wla_servidor_dex3.sh: FLUXO 4, AMOSTRAS 1, RUIDO 1.0)
    args = Namespace(ckpt_path=a.ckpt_path, instruction="", unnorm_key=a.unnorm_key, use_bf16=True,
                     image_size=[336, 448], debug_save_dir=None, lora_run=a.lora_run, lora_passo=a.lora_passo,
                     profundidade="auto", atencao=0, atencao_porta=8602, barras="borrar", tato_sens_s=0.0,
                     grava_prof_s=0.0, passos_fluxo=4, amostras=1, escala_ruido=1.0, host="", port=0)
    import logging
    logging.basicConfig(level=logging.WARNING, force=True)   # o oficial tem um logging.info quebrado (2 %s, 1 arg)
    logging.getLogger().setLevel(logging.WARNING)
    wla = S.ServidorDex3(args)

    import treina_lora_er1 as T
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(T.ER1)
    er1 = AutoModelForImageTextToText.from_pretrained(T.ER1, dtype=torch.bfloat16, device_map="cuda").eval()
    if a.adaptador_er1:
        from peft import PeftModel
        er1 = PeftModel.from_pretrained(er1, a.adaptador_er1).eval()

    fh = open(a.saida, "w")
    for run in map(Path, a.runs):
        cons = [json.loads(l) for l in open(run / "consultas.jsonl")][:: a.cada]
        print(f"\n=== {run.name}: {len(cons)} consultas ===", flush=True)
        for c in cons:
            n = c["n"]
            base = run / f"{n:04d}"
            if not (base.with_suffix(".npz")).exists():
                continue
            z = np.load(base.with_suffix(".npz"))
            q = z["q_medido"].astype(np.float32)
            ee = {l: z[f"ee_medido_{l}"].astype(np.float32) for l in ("left", "right")}
            img = {k: cv2.imread(str(run / f"{n:04d}_{k}.jpg")) for k in ("cabeca", "punho_dir", "punho_esq")}
            obs = {"observation.images.cam_left_high": img["cabeca"],
                   "observation.state.left_ee_6d": ee["left"], "observation.state.right_ee_6d": ee["right"],
                   "observation.state.lower_body": q[:15]}
            for l in ("left", "right"):
                obs[f"observation.state.{l}_gripper"] = np.zeros(1, np.float32)
                obs[f"observation.state.{l}_fig6d"] = np.zeros(6, np.float32)
                obs[f"observation.state.{l}_pressure"] = np.zeros(9, np.float32)
            if img["punho_dir"] is not None and img["punho_esq"] is not None:
                obs["observation.images.wrist_left"] = img["punho_esq"]
                obs["observation.images.wrist_right"] = img["punho_dir"]

            # --- ER-1: a ordem deste segundo, só com as imagens de AGORA ---
            t0 = time.time()
            ims = [str(run / f"{n:04d}_cabeca.jpg"), str(run / f"{n:04d}_punho_dir.jpg")]
            segura = c["garras_agora"]["right"] < 4.5   # 5.4 = aberta; 3.8 = fechada segurando
            r_dentro = ""
            if a.v4:   # ER-1 v4: treinado para dar a ordem inteira numa pergunta só (ordens_v4.PROMPT)
                txt = T.responde(er1, proc, ims, ordens_v4.pergunta(c["frase"], segura), max_tokens=24).split("\n")[0].strip()
                alvo, r_dir, r_fecha = "", "", "yes" if txt.startswith("Close") else "no"
            else:
                alvo = T.responde(er1, proc, ims, P_ALVO.format(tarefa=c["frase"], estado="empty" if not segura else
                                  "holding something", pergunta=Q_SEGURA if segura else Q_LIVRE), max_tokens=12)
                alvo = alvo.strip().split("\n")[0].strip().strip('".,').lower().replace("the x", "the X")
                r_dir = T.responde(er1, proc, ims, P_DIR.format(alvo=alvo or "the object"), max_tokens=8)
                r_fecha = T.responde(er1, proc, ims, P_FECHA.format(alvo=alvo or "the object"), max_tokens=4)
                fecha = r_fecha.lower().startswith("yes")
                if fecha and a.portao and not segura:   # PORTÃO: confirma no punho que o alvo está ENTRE os dedos
                    r_dentro = T.responde(er1, proc, [ims[1]], P_DENTRO.format(alvo=alvo or "the object"), max_tokens=4)
                    fecha = r_dentro.lower().startswith("yes")
                txt = ordem(alvo, dirs_de(r_dir), fecha, segura)
            ms_er1 = int((time.time() - t0) * 1000)

            linha = {"run": run.name, "n": n, "t": c.get("t"), "frase": c["frase"],
                     "mao_medida_cm": [round(float(v) * 100, 1) for v in ee["right"][:3]],
                     "yaw_cintura_agora": round(float(q[12]), 3),
                     "er1": {"alvo": alvo, "direcao": r_dir, "fechar": r_fecha, "portao": r_dentro, "segura": bool(segura), "ordem": txt, "ms": ms_er1}}
            grav = {"action.right_ee_rpy": z["acao__right_ee_rpy"][None], "action.lower_body": z["acao__lower_body"][None]}
            if "acao__right_fig6d" in z:
                grav["action.right_fig6d"] = z["acao__right_fig6d"][None]
            linha["gravado"] = resumo(grav, ee["right"], q)
            for nome, instr in (("frase", c["frase"]), ("ordem_er1", txt), ("fechar", FECHAR)):
                o = dict(obs, instruction=instr)
                torch.manual_seed(a.semente + n)
                np.random.seed(a.semente + n)
                linha[nome] = resumo(wla.get_action(o), ee["right"], q)
            fh.write(json.dumps(linha, ensure_ascii=False) + "\n")
            fh.flush()
            g, f_, e_, x_ = linha["gravado"], linha["frase"], linha["ordem_er1"], linha["fechar"]
            print(f"{run.name[-6:]} #{n:3d} mão {linha['mao_medida_cm']} | ER-1: {txt!r} ({ms_er1} ms)\n"
                  f"      gravado Δ{g['delta_cm']} dedos {g['dedos_agora_fim']} | frase Δ{f_['delta_cm']} dedos "
                  f"{f_['dedos_agora_fim']} yaw {f_['yaw_fim']} | ordem Δ{e_['delta_cm']} dedos {e_['dedos_agora_fim']} "
                  f"yaw {e_['yaw_fim']} | fechar dedos {x_['dedos_agora_fim']}", flush=True)
    fh.close()
    print("✅", a.saida)


if __name__ == "__main__":
    main()
