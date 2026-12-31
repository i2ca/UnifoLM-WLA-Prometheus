"""mcp_gemini.py PORTA FERRAMENTAS.json: as ferramentas do servidor_gemini.py para o Claude Code (MCP por stdio, sem dependências)."""
import json, sys, urllib.request
PORTA, F = sys.argv[1], json.load(open(sys.argv[2]))
def chama(nome, e):
    q = urllib.request.Request(f"http://127.0.0.1:{PORTA}/ferramenta", data=json.dumps({"nome": nome, "entrada": e}).encode(), headers={"Content-Type": "application/json"})
    try: r = json.loads(urllib.request.urlopen(q, timeout=90).read())["resultado"]
    except Exception as x: r = f"erro: o servidor do robô não respondeu ({x})"
    return [{"type": "text", "text": b["text"]} if b["type"] == "text" else {"type": "image", "data": b["source"]["data"], "mimeType": "image/jpeg"} for b in r] if isinstance(r, list) else [{"type": "text", "text": str(r)}]
for linha in sys.stdin:
    m = json.loads(linha); k = m.get("method")
    if "id" not in m: continue
    if k == "initialize": r = {"protocolVersion": m["params"]["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "robo", "version": "1"}}
    elif k == "tools/list": r = {"tools": [{"name": f["name"], "description": f["description"], "inputSchema": f["parameters"]} for f in F]}
    elif k == "tools/call": r = {"content": chama(m["params"]["name"], m["params"].get("arguments") or {})}
    else: r = {}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
