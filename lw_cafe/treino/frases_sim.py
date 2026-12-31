"""Uma frase certa e uma errada (da mesma cena) por tarefa: tabela fixa combinada em 29/12/2026."""
FRASES = {
    "pegar_a_caneca": "Pick up the white mug.",
    "colocar_a_caneca_no_coador": "Place the white mug under the coffee dripper.",
    "pegar_a_caneca_do_coador": "Pick up the white mug from under the coffee dripper.",
    "colocar_a_caneca_na_bancada": "Place the white mug on the counter.",
    "pegar_a_chaleira": "Pick up the electric kettle by its handle.",
    "derramar_a_chaleira_no_coador": "Pour the kettle into the coffee dripper.",
    "colocar_a_chaleira_na_base": "Place the kettle on its base.",
    "fazer_o_café": "Make the coffee: put the white mug under the dripper, pour the kettle into the dripper, put the kettle back on its base, then take the mug out and leave it on the counter.",
    "abrir_a_tampa_do_pote_de_café": "Open the lid of the coffee jar.",
    "fechar_a_tampa_do_pote_de_café": "Close the lid of the coffee jar."}
_E = {"pegar_a_caneca": "pegar_a_chaleira", "colocar_a_caneca_no_coador": "colocar_a_caneca_na_bancada", "pegar_a_caneca_do_coador": "pegar_a_chaleira",
      "colocar_a_caneca_na_bancada": "colocar_a_caneca_no_coador", "pegar_a_chaleira": "pegar_a_caneca", "derramar_a_chaleira_no_coador": "colocar_a_chaleira_na_base",
      "colocar_a_chaleira_na_base": "derramar_a_chaleira_no_coador", "abrir_a_tampa_do_pote_de_café": "pegar_a_caneca", "fechar_a_tampa_do_pote_de_café": "colocar_a_caneca_na_bancada"}
ERRADA = {FRASES[a]: FRASES[b] for a, b in _E.items()}
NOME = {f: t for t, f in FRASES.items()}
