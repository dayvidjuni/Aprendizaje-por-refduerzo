"""Comprueba la compilación de producción en Chromium con datos reales del backend."""

import argparse
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check_lunar(page):
    with page.expect_response(lambda r: "dqn_ep600_seed10000" in r.url) as response:
        page.get_by_role("link", name="LunarLander", exact=True).click()
    episode = response.value.json()
    expect(page.get_by_text("Checkpoint del episodio 600", exact=False)).to_be_visible()
    expect(page.locator("canvas")).to_be_visible()
    first = page.locator("canvas").evaluate("(canvas) => canvas.toDataURL()")
    page.get_by_role("button", name="Reiniciar", exact=True).click()
    seek = page.get_by_role("slider", name="Posición en el episodio")
    seek.press("End")
    expect(page.get_by_text(f"{episode['length']} / {episode['length']}", exact=True)).to_be_visible()
    expect(page.get_by_role("status").filter(has_text=f"en {episode['length']} pasos")).to_be_visible()
    page.wait_for_function("(initial) => document.querySelector('canvas').toDataURL() !== initial", arg=first)
    with page.expect_response(lambda r: "dqn_ep000_seed10000" in r.url) as response:
        page.get_by_role("button", name="0", exact=True).click()
    assert response.value.json()["checkpoint"] == 0
    expect(page.get_by_text("Checkpoint del episodio 0", exact=False)).to_be_visible()
    with page.expect_response(lambda r: r.url.endswith("/api/lunar/compare")) as response:
        page.get_by_role("tab", name="Comparación", exact=True).click()
    pair = response.value.json()
    assert pair["dqn"]["frames"][0]["obs"] == pair["ddqn"]["frames"][0]["obs"]
    assert pair["dqn"]["terrain"] == pair["ddqn"]["terrain"]
    expect(page.locator("canvas")).to_have_count(2)
    expect(seek).to_have_count(1)
    page.get_by_role("button", name="Reiniciar", exact=True).click()
    expect(seek).to_have_value("0")
    page.get_by_role("button", name="Reproducir", exact=True).click()
    page.get_by_role("button", name="Pausar", exact=True).click()
    seek.press("End")
    expect(page.get_by_role("status").filter(has_text="pasos")).to_have_count(2)
    page.get_by_role("tab", name="Agente aleatorio").click()
    expect(page.locator("canvas")).to_have_count(2)
    page.get_by_role("tab", name="Experimentación").click()
    page.get_by_role("button", name="Ejecutar inferencia").click()
    expect(page.get_by_role("heading", name="Historial de esta sesión")).to_be_visible()
    page.get_by_role("tab", name="Análisis", exact=True).click()
    expect(page.locator(".js-plotly-plot .main-svg").first).to_be_visible()


def check_inventory(page):
    with page.expect_response(lambda r: r.url.endswith("/api/inventory/simulate")) as response:
        page.get_by_role("link", name="Inventarios", exact=True).click()
    ppo = response.value.json()
    initial = ppo["days"][0]["inventory_start"]
    expect(page.get_by_role("img", name=f"Almacén con {initial} unidades de 150")).to_be_visible()
    page.get_by_role("button", name="Avanzar un día").click()
    end = ppo["days"][0]["inventory_end"]
    expect(page.get_by_role("img", name=f"Almacén con {end} unidades de 150")).to_be_visible()
    page.get_by_role("button", name="Avanzar un día").click()
    with page.expect_response(lambda r: r.url.endswith("/api/inventory/simulate")) as response:
        page.get_by_role("button", name="Política (s, S)", exact=True).click()
    assert response.value.json()["policy"] == "sS"
    expect(page.get_by_role("img", name=f"Almacén con {initial} unidades de 150")).to_be_visible()
    with page.expect_response(lambda r: r.url.endswith("/api/inventory/compare")) as response:
        page.get_by_role("tab", name="PPO vs. política (s, S)").click()
    pair = response.value.json()
    assert [d["demand"] for d in pair["PPO"]["days"]] == [d["demand"] for d in pair["sS"]["days"]]
    expect(page.get_by_role("img", name=re.compile("Almacén con"))).to_have_count(2)
    page.get_by_role("button", name="Avanzar un día").click()
    expect(page.get_by_role("heading", name="Totales del episodio simulado")).to_be_visible()
    page.get_by_role("tab", name="Análisis económico").click()
    expect(page.locator(".js-plotly-plot .main-svg").first).to_be_visible()
    page.get_by_role("tab", name="Configuración de escenarios").click()
    page.get_by_role("spinbutton", name=re.compile("Precio de venta")).fill("15")
    page.get_by_role("button", name="Aplicar configuración").click()
    page.get_by_role("tab", name="Simulación individual").click()
    expect(page.get_by_text("Los parámetros difieren", exact=False)).to_be_visible()


def check_results(page):
    page.get_by_role("link", name="Resultados", exact=True).click()
    expect(page.get_by_role("heading", name=re.compile("Evaluación final sin exploración"))).to_be_visible()
    expect(page.locator(".js-plotly-plot .main-svg").first).to_be_visible()
    page.get_by_role("tab", name=re.compile("Reto 5")).click()
    expect(page.locator(".js-plotly-plot .main-svg").first).to_be_visible()
    page.get_by_role("tab", name="Exportar CSV").click()
    for name, source in (
        ("lunar_resumen_final", "experiments/lunar/results/final_summary_by_algo.csv"),
        ("inventario_episodios", "experiments/inventory/results/eval_episodes.csv"),
    ):
        with page.expect_download() as download:
            page.locator(f"a[href='/api/export/{name}.csv']").click()
        assert download.value.path().read_bytes() == (ROOT / source).read_bytes()


def main(base):
    with sync_playwright() as pw, pw.chromium.launch() as browser:
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        page.goto(base)
        expect(page.locator("h1")).to_be_visible()
        check_lunar(page)
        check_inventory(page)
        check_results(page)
        for label, path in (("Fundamentos", "fundamentos"), ("Metodología", "metodologia"), ("Acerca de", "acerca"), ("Inicio", "")):
            page.get_by_role("link", name=label, exact=True).first.click()
            expect(page).to_have_url(re.compile(f"#/{path}$"))
            expect(page.locator("h1")).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        for path in ("/", "/lunar", "/inventario"):
            page.goto(f"{base}/#{path}")
            expect(page.locator("h1")).to_be_visible()
            if path == "/inventario":
                page.get_by_role("tab", name="Configuración de escenarios").click()
                expect(page.get_by_role("heading", name="Parámetros económicos")).to_be_visible()
            width = page.evaluate("document.documentElement.scrollWidth")
            assert width <= 390, (path, width)
        assert not errors, errors
    print("Chromium: navegación, controles, simulaciones, gráficas, 2 descargas y 3 vistas móviles verificados.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    main(parser.parse_args().base.rstrip("/"))
