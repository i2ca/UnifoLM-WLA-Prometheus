"""GUIA NA INFERÊNCIA (estilo CAG do LIBERO-CF / classifier-free guidance) nos MESMOS 170 quadros do teste de troca
(16/11/2026). Em cada passo do fluxo:  v = v(ℓ0) + w · (v(ℓ) - v(ℓ0)),  ℓ0 = frase neutra, mesmo ruído e mesmo x_t.
Pergunta do artigo: guiar na inferência faz um modelo que IGNORA a frase (v13n) obedecer? E soma ao contraste (v13a)?

    cd ~/DEV/unifolm-wla-lora && CUDA_VISIBLE_DEVICES=0 WLA_TATO=1 python .../testes_cag.py \\
        --modelos playground/Checkpoints/prometheus_v13n:15000 playground/Checkpoints/prometheus_v13a:15000 \\
        --dados .../dados_prometheus_cafe2.yaml --saida /data/mrwlker/testes_v13_cag
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import testes_v12 as T  # noqa: E402

W = (0.0, 1.0, 2.0, 4.0)        # w=1 = sem guia (só a frase); w=0 = só a neutra


def ocultos(m, examples):
    """O que QwenMMDiT.predict_action calcula antes do action head (cópia, para rodar o head duas vezes)."""
    from unifolm_wla.model.framework.VLM4A import QwenMMDiT as Q
    if isinstance(examples, dict):
        examples = Q._adapt_multi_source_batch(examples)
    imgs = [Q.to_pil_preserve(e["image"]) for e in examples]
    tam = getattr(m.config.datasets.vla_data, "obs_image_size", None)
    if tam:
        imgs = Q.resize_images(imgs, target_size=tam)
    qi = m.qwen_vl_interface.build_qwenvl_inputs(images=imgs, instructions=[e["lang"] for e in examples],
                                                 image_roles=[e.get("image_roles") for e in examples],
                                                 arm_types=[e.get("arm_type") for e in examples], add_generation_prompt=False)
    am = qi.get("attention_mask", None)
    am = am.to(dtype=torch.bool) if am is not None else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m.qwen_vl_interface(**qi, robot_states=m._build_projector_state(examples), output_attentions=False,
                                  output_hidden_states=True, return_dict=True)
        h = out.hidden_states[-1]
    st = None if m._use_state_projector else Q._build_state_tensor(examples, h.device, h.dtype, training=False)
    mask = (torch.tensor(np.array([e["action_mask"] for e in examples]), device=h.device, dtype=h.dtype)
            if "action_mask" in examples[0] else None)
    return h, am, st, mask, m._build_body_type_ids(examples, h.device)


@torch.no_grad()
def amostra_guiada(head, c, u, w, semente):
    """O laço de MMDiT_ActionHeader.predict_action com duas velocidades por passo."""
    hc, amc, st, mask, bt = c
    hu, amu, _, _, _ = u
    B = hc.shape[0]
    g = torch.Generator(device=hc.device).manual_seed(semente)
    a = torch.randn((B, head.action_horizon, head.action_output_dim), generator=g, device=hc.device, dtype=torch.float32)
    mp = mask.float().unsqueeze(1).expand(-1, head.action_horizon, -1).contiguous() if mask is not None else None
    if mp is not None:
        a = a * mp
    n = head.num_inference_timesteps
    sf = head.state_encoder(st) if (head.state_encoder is not None and st is not None) else None

    def vel(a, vl, am, ts):
        ei = torch.cat([a, mp], dim=2) if mp is not None else a
        af = head._add_embodiment_embed(head._add_action_pos_embed(head.action_encoder(ei, ts), a.device), bt)
        hs = torch.cat((sf, af), dim=1) if sf is not None else af
        mo = head._add_embodiment_embed_dec(head.model(hidden_states=hs, encoder_hidden_states=vl,
                                                       encoder_attention_mask=am, timestep=ts), bt)
        return head.action_decoder(mo)[:, -head.action_horizon:]

    with torch.autocast("cuda", dtype=torch.float32):
        for k in range(n):
            ts = torch.full((B,), int(k / n * head.num_timestep_buckets), device=hc.device)
            vc = vel(a, hc, amc, ts)
            if w == 1.0:
                v = vc
            else:
                vu = vel(a, hu, amu, ts)
                v = vu + w * (vc - vu)
            a = a + v / n
            if mp is not None:
                a = a * mp
    return a.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", required=True)
    ap.add_argument("--dados", required=True)
    ap.add_argument("--split", default="/data/mrwlker/wla_cafe2/split.json")
    ap.add_argument("--base", default="playground/Pretrained_models/UnifoLM-WLA-1.0-Base/checkpoints/model.safetensors")
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--saida", required=True)
    a = ap.parse_args()
    import wla_v2
    from unifolm_wla.dataloader.multi_source_dataset.dataloader import collate_fn, create_training_dataloader
    from valida_wla import carrega
    split = json.load(open(a.split))
    _, ds = create_training_dataloader(a.dados, batch_size=1, num_workers=0, pin_memory=False, shuffle=False)
    nomes = sorted(split)
    d02 = next(n for n in nomes if "_02_" in n)
    d03 = next(n for n in nomes if "_03_" in n)
    S, alvos = T.amostras(ds, {d02, d03}, split, np.linspace(0.05, 0.85, 17))
    I = [ds[int(s[0])] for s in S]
    tarefa_ds = {n: next(it["task"] for it, s in zip(I, S) if s[2] == n) for n in (d02, d03)}
    ep = np.array([f"{s[2]}#{s[3]}" for s in S])
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    res = json.load(open(saida / "resultados.json")) if (saida / "resultados.json").exists() else {}
    for mod in a.modelos:
        run, passo = mod.rsplit(":", 1)
        nome = f"{Path(run).name}@{passo}"
        m = carrega(a.base, Path(run), passo)
        frases = wla_v2.frases_do_run(Path(run))
        F = lambda t: frases.get(t, t)  # noqa: E731   (no v13n: a frase do passo, que ele nunca viu como sinal)
        certa = [F(tarefa_ds[s[2]]) for s in S]
        rival = [F(tarefa_ds[d03 if s[2] == d02 else d02]) for s in S]
        r = res.setdefault(nome, {})
        for cond, ts in (("certa", certa), ("trocada", rival)):
            for w in W:
                X = []
                for i in range(0, len(S), a.lote):
                    bc = collate_fn(T.com_tarefa(I[i:i + a.lote], ts[i:i + a.lote]))
                    bu = collate_fn(T.com_tarefa(I[i:i + a.lote], [T.NEUTRA] * len(I[i:i + a.lote])))
                    P = amostra_guiada(m.action_model, ocultos(m, bc), ocultos(m, bu), w, 1000 + i)
                    X += [T.caminho(P[j], I[i + j], S[i + j][1]) for j in range(len(P))]
                X = np.stack(X)
                certo, rivl = [], []
                for i, s in enumerate(S):
                    At, Ar = alvos[s[2]], alvos[d03 if s[2] == d02 else d02]
                    p0, e = s[1][:3], X[i, -1]
                    gt = np.linalg.norm(p0 - At) - np.linalg.norm(e - At)
                    gr = np.linalg.norm(p0 - Ar) - np.linalg.norm(e - Ar)
                    certo.append(gt > gr)
                    rivl.append(gr > gt)
                r[f"{cond}_w{w}"] = {"vai_certo_%": 100 * float(np.mean(certo)), "vai_rival_%": 100 * float(np.mean(rivl))}
                np.savez_compressed(saida / f"cag_{nome}_{cond}_w{w}.npz", X=X, ep=ep)
                print(f"{nome} {cond:8s} w={w}: certo {r[f'{cond}_w{w}']['vai_certo_%']:.1f}% | rival {r[f'{cond}_w{w}']['vai_rival_%']:.1f}%", flush=True)
        json.dump(res, open(saida / "resultados.json", "w"), indent=1)
        del m
        torch.cuda.empty_cache()
    print("✅", saida / "resultados.json")


if __name__ == "__main__":
    main()
