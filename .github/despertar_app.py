"""Abre la app de Streamlit y, si está dormida, la despierta.

Streamlit Community Cloud duerme las apps que pasan unas horas sin visitas.
Lo corre .github/workflows/despertar-app.yml cada 6 horas.
"""

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

URL = "https://modelo-desistimiento-de-clientes-gvdkeqyvdkx8gyfinsabmx.streamlit.app/"
TITULO = "Probabilidad de Desistimiento de Clientes"

with sync_playwright() as p:
    navegador = p.chromium.launch(channel="chrome")  # el Chrome que ya trae el runner
    pagina = navegador.new_page()
    pagina.goto(URL, timeout=60_000)
    boton = pagina.get_by_role("button", name="Yes, get this app back up!")
    try:
        boton.wait_for(timeout=15_000)
    except PlaywrightTimeout:
        print("Ya estaba despierta.")
    else:
        boton.click()
        print("Estaba dormida: la desperté.")
    # La app corre dentro de un iframe; arrancar puede tardar un par de minutos.
    pagina.frame_locator("iframe").first.get_by_text(TITULO).wait_for(timeout=300_000)
    print("La app respondió.")
    navegador.close()
