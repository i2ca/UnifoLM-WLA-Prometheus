"""Configs do cafe_sim_c1 a partir das do v16 (que rodou): muda só o que está escrito aqui."""
import yaml, sys
W = "/home/mrwlker/DEV/unifolm-wla-lora/"; D = "/data/mrwlker/cafe_sim_v1/"
d = yaml.safe_load(open(W + "unifolm_wla/dataloader/multi_source_dataset/configs/prometheus_v16.yaml")); x = next(e for e in d["datasets"] if e["name"] == "Prometheus_Cafe3")
x.update(name="Prometheus_Sim_Cafe", data_path="Prometheus_Sim_Cafe_C1/"); x["image_keys"] = [k for k in x["image_keys"] if "wrist" not in k["key"]]
for k in ("left_pressure", "right_pressure"): x["state_keys"].pop(k)
d.update(datasets=[x], cache_dir=D + "cache", image_roles=["head_left", "head_depth"]); yaml.safe_dump(d, open(D + "dados_c1.yaml", "w"), sort_keys=False, allow_unicode=True)
c = yaml.safe_load(open("/home/mrwlker/DEV/unifolm-wla-lora/playground/Checkpoints/prometheus_v16/config.full.yaml")); t = c["trainer"]
for k in ("cotreino", "v13"): t.pop(k, None)
v = t["v2"]; v.update(split=D + "split_c1.json", val_cache=D + "val_c1.pt", val_lotes=36, val_lote=4, val_intervalo=1000, frases=None)
for k in ("lingua_contraste", "rivais_extra", "desliga_camera", "fontes"): v.pop(k, None)
v["pesos"].update(left_xyz_rotvec=3.0, left_fig6d=3.0)      # pote e tampa são com a mão ESQUERDA
t["sim"] = {"troca_cada": 8, "margem": .2}
# domínio novo: lr do v9 (o dobro do v14-v16, que só afinavam o mesmo robô e a mesma mesa)
for k in t["learning_rate"]: t["learning_rate"][k] = float(t["learning_rate"][k]) * 2
t.update(partir_de="playground/Checkpoints/prometheus_v16/final_model/model.safetensors", partir_de_com_lora=True, save_interval=1000, eval_interval=10**9, num_warmup_steps=200, gradient_accumulation_steps=2, teste_curto=0)
c["datasets"]["vla_data"].update(data_config_path=D + "dados_c1.yaml", per_device_batch_size=4, num_workers=12); c.update(run_id="cafe_sim_c1", output_dir="./playground/Checkpoints/cafe_sim_c1")
yaml.safe_dump(c, open(D + "cafe_sim_c1.yaml", "w"), sort_keys=False, allow_unicode=True); print(yaml.safe_dump(t, sort_keys=False, allow_unicode=True))
