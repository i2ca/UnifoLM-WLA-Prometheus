"""Dados e configs do v18 a partir das do v17.   python monta_v18.py
Pastas de atalhos (nomes únicos: as cozinhas repetem os nomes das tarefas) + split + repetição para cada grupo ter a sua fatia."""
import copy, glob, json, os, yaml
import pyarrow.parquet as pq
D, U = "/data/mrwlker/wla_v18/", "/data/mrwlker/unifolm_data/"; os.makedirs(D + "dados", exist_ok=True)
d = yaml.safe_load(open("/data/mrwlker/wla_v17/dados_v17.yaml")); c = yaml.safe_load(open("/data/mrwlker/wla_v17/prometheus_v17.yaml"))
s = json.load(open("/data/mrwlker/wla_v16/split.json"))
SABE = {"pegar_a_caneca", "pegar_a_chaleira", "colocar_a_caneca_no_coador"}        # o v16 já faz com dados reais: na simulação o caminho é outro
sim = d["datasets"].pop(); assert sim["name"] == "Prometheus_Sim_Cafe"
mol = next(e for e in yaml.safe_load(open(os.path.expanduser("~/DEV/unifolm-wla-lora/unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v12.yaml")))["datasets"] if e["name"] == "U12_unitree")


def liga(grupo, pares):
    os.makedirs(D + "dados/" + grupo, exist_ok=True)
    for nome, de in pares:
        a = f"{D}dados/{grupo}/{nome}"
        if not os.path.islink(a): os.symlink(os.path.realpath(de), a)
        assert os.path.realpath(a) == os.path.realpath(de), a


G = {"V18_Sim45_Novas": [], "V18_Sim45_Sabe": [], "V18_Sim123": []}
for coz, pasta, sp in (("C45", "Prometheus_Sim_Cafe_C45_completo", "cafe_sim_v2/split_c45_completo.json"), *((f"C{i}", f"Prometheus_Sim_Cafe_C{i}", f"cafe_sim_v1/split_c{i}.json") for i in (1, 2, 3))):
    q = json.load(open("/data/mrwlker/" + sp))
    for t in sorted(os.listdir(U + pasta)):
        n = f"{coz}_{t}"; s[n] = q[t]; k = t.replace("Sim_Cafe_", "")
        G["V18_Sim123" if coz != "C45" else "V18_Sim45_Sabe" if k in SABE else "V18_Sim45_Novas"].append((n, U + pasta + "/" + t))
G["V18_Unitree"] = [(t, U + "U12_unitree/" + t) for t in sorted(os.listdir(U + "U12_unitree"))]
for g, p in G.items():
    liga(g, p); e = copy.deepcopy(mol if g == "V18_Unitree" else sim); e.update(name=g, data_path=D + "dados/" + g + "/"); d["datasets"].append(e)
for x, cam, fps in (("T8_cam_left_high", "cam_left_high", 30), ("T8_head_camera", "head_camera", 30), ("T8_cam_head", "cam_head", 30), ("T8_ego_view", "ego_view", 20)):
    e = copy.deepcopy(mol); e.update(name="V18_" + x, data_path=x + "/", source_fps=fps); e["image_keys"] = [{"key": "observation.images." + cam, "role": "head_left"}]; d["datasets"].append(e)
json.dump(s, open(D + "split.json", "w"), indent=1); d["cache_dir"] = D + "cache"
yaml.safe_dump(d, open(D + "dados_v18.yaml", "w"), sort_keys=False, allow_unicode=True)


def epoca(e, alfa):      # amostras de uma época antes do "repete" (a conta do wla_v2: tarefas igualadas pela maior)
    r = []
    for t in sorted(glob.glob(os.path.join(d["data_base"], e["data_path"]) + "*/")):
        if not os.path.exists(t + "meta/info.json"): continue
        n = os.path.basename(t.rstrip("/")); L = {}
        for f in glob.glob(t + "meta/episodes/**/*.parquet", recursive=True):
            b = pq.read_table(f, columns=["episode_index", "length"]).to_pydict(); L.update(zip(b["episode_index"], b["length"]))
        r.append(sum(L[i] for i in s[n]["treino"]) if n in s else sum(L.values()))
    m = max(r); return sum(x * (m / x) ** alfa for x in r), len(r)


FATIA = {"V18_Sim45_Novas": .20, "V18_Sim45_Sabe": .04, "V18_Sim123": .06, "V18_Unitree": .06, "V18_T8_cam_left_high": .01, "V18_T8_head_camera": .01, "V18_T8_cam_head": .01, "V18_T8_ego_view": .01}
t = c["trainer"]; v = t["v2"]; F = {"Prometheus_Cafe2": {}, "Prometheus_Cafe3": {"repete": 2.0}, "Prometheus_V9": {}, "Prometheus_V7": {}, "Prometheus_Medido": {}}
E = {e["name"]: e for e in d["datasets"]}; real = sum(epoca(E[n], 1.)[0] * F[n].get("repete", 1) for n in F); tot = real / (1 - sum(FATIA.values()))
for n in F: F[n]["dedos"] = 2
for n, f in FATIA.items():
    a = .5 if n in ("V18_Unitree", "V18_T8_cam_left_high") else 1.; m, k = epoca(E[n], a); F[n] = {"repete": round(f * tot / m, 4), "alfa": a, **({"dedos": 2} if "Sim" in n else {})}; print(f"{n}: {k} tarefas, {m:.0f} amostras, repete {F[n]['repete']} -> {f:.0%}")
print(f"reais: {real:.0f} -> {real / tot:.0%} | época {tot:.0f} | nomes no split {len(s)}")
v.update(split=D + "split.json", fontes=F, val_intervalo=1000); v["aumento_imagem"].update(brilho=.4, contraste=.3, saturacao=.4)
LG = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"; VI = r".*visual\.(blocks\..*\.(attn\.(qkv|proj)|mlp\.linear_fc[12])|merger\.linear_fc[12]|deepstack_merger_list\..*\.linear_fc[12])"
assert t["lora"]["qwen_vl_interface"]["target_modules"] == LG
t["lora"]["qwen_vl_interface"]["target_modules"] = f"({LG}|{VI})"
t["lora"]["action_model"].update(r=64, lora_alpha=128, target_modules=r".*transformer_blocks\..*\.(attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)|(action_mlp|txt_mlp)\.net\.(0\.proj|2))")
t["learning_rate"] = {"base": 5e-5, "action_model": 1e-4}; t.pop("v17")
t["v18"] = {"piora": 1.2, "referencia": {"caneca/erro_mao_dir_cm": 2.27, "coador/erro_mao_dir_cm": 1.53}, "alvo_linguagem": LG, "alvo_visao": VI}
t.update(save_interval=1000, num_warmup_steps=500, gradient_accumulation_steps=4, max_train_steps=20000); c["run_id"] = "prometheus_v18"
c["datasets"]["vla_data"]["data_config_path"] = D + "dados_v18.yaml"
yaml.safe_dump(c, open(D + "prometheus_v18.yaml", "w"), sort_keys=False, allow_unicode=True)
