"""Configs do v17 a partir das do v16: muda só o que está escrito aqui.   python monta_v17.py"""
import copy, glob, json, os, sys, yaml
sys.path.insert(0, os.path.expanduser("~/lw_cafe_treino")); from frases_sim import ERRADA
A = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/data/mrwlker/wla_v17/"; U = "/data/mrwlker/unifolm_data/"; S = "Prometheus_Sim_Cafe_C45"; os.makedirs(D, exist_ok=True)
d = yaml.safe_load(open(A + "dados_prometheus_v16.yaml")); c = yaml.safe_load(open(A + "prometheus_v16.yaml"))
x = copy.deepcopy(next(e for e in d["datasets"] if e["name"] == "Prometheus_Cafe3")); x.update(name="Prometheus_Sim_Cafe", data_path=S + "/")
I = [json.load(open(f)) for f in sorted(glob.glob(U + S + "/*/meta/info.json"))]; F = set(I[0]["features"])
x["image_keys"] = [k for k in x["image_keys"] if k["key"] in F]; x["state_keys"] = {k: v for k, v in x["state_keys"].items() if v in F}
d["datasets"].append(x); d.update(cache_dir=D + "cache", data_base=U.rstrip("/")); yaml.safe_dump(d, open(D + "dados_v17.yaml", "w"), sort_keys=False, allow_unicode=True)
s = json.load(open("/data/mrwlker/wla_v16/split.json")); n0 = len(s); s2 = json.load(open("/data/mrwlker/cafe_sim_v2/split_c45.json")); assert not set(s) & set(s2); s.update(s2); json.dump(s, open(D + "split.json", "w"), indent=1)
t = c["trainer"]; v = t["v2"]; t.pop("cotreino")            # perguntas só treinavam o VLM, que agora está congelado
sim = len(I) * max(i["total_frames"] for i in I) * .9; real = 273752; rep = round(real / 3 / sim, 3)    # simulado = 25% das amostras
v.update(split=D + "split.json", val_cache="/data/mrwlker/wla_v16/val_v16.pt", val_intervalo=500); v["fontes"]["Prometheus_Sim_Cafe"] = {"repete": rep}
for f, r in ERRADA.items(): v["rivais_extra"].setdefault(f, [r])
t["lora"]["action_model"] = dict(enabled=True, r=16, lora_alpha=32, lora_dropout=.05, bias="none", target_modules=["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"])
t["learning_rate"] = {"base": 1e-4, "action_model": 1e-4}; t["v17"] = {"piora": 1.2}
t.update(partir_de="playground/Checkpoints/prometheus_v16/checkpoints/steps_2500_model.safetensors", partir_de_com_lora=True, save_interval=500, eval_interval=10**9, num_warmup_steps=100, gradient_accumulation_steps=2, teste_curto=0)
c["datasets"]["vla_data"].update(data_config_path=D + "dados_v17.yaml", per_device_batch_size=4, num_workers=12)
yaml.safe_dump(c, open(D + "prometheus_v17.yaml", "w"), sort_keys=False, allow_unicode=True)
print("sim", len(I), "tarefas", sum(i["total_episodes"] for i in I), "eps | repete", rep, "| cameras", [k["role"] for k in x["image_keys"]], "| estado", list(x["state_keys"]), "| split", n0, "+", len(s2))
