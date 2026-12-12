import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "academic" / "capturas"
BASE = "http://127.0.0.1:8000/#"

SHOTS = [
    ("01_inicio", "/", [], 1500),
    ("02_fundamentos", "/fundamentos", [], 1500),
    ("03_fundamentos_double_dqn", "/fundamentos", [("scroll", "#ddqn")], 1200),
    ("04_lunar_evolucion_ep600", "/lunar", [], 4500),
    ("05_lunar_evolucion_ep0", "/lunar", [("click", "role=button[name=\"0\"]")], 2500),
    ("06_lunar_comparacion", "/lunar", [("click", "role=tab[name=/Comparación/]")], 6000),
    ("07_lunar_aleatorio", "/lunar", [("click", "role=tab[name=/aleatorio/]")], 3500),
    ("08_lunar_analisis", "/lunar", [("click", "role=tab[name=/Análisis/]")], 3500),
    ("09_inventario_individual", "/inventario", [("click", "text=Avanzar un día"), ("click", "text=Avanzar un día"), ("click", "text=Avanzar un día")], 2500),
    ("10_inventario_comparacion", "/inventario", [("click", "role=tab[name=/PPO vs/]"), ("click", "text=Avanzar un día"), ("click", "text=Avanzar un día")], 3000),
    ("11_inventario_analisis", "/inventario", [("click", "role=tab[name=/Análisis económico/]")], 3500),
    ("12_inventario_configuracion", "/inventario", [("click", "role=tab[name=/Configuración/]")], 1500),
    ("13_resultados_lunar", "/resultados", [], 3500),
    ("14_resultados_inventario", "/resultados", [("click", "role=tab[name=/Inventarios/]")], 3500),
    ("15_metodologia", "/metodologia", [], 1500),
    ("16_acerca", "/acerca", [], 1200),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        for name, route, actions, wait in SHOTS:
            if only and name not in only:
                continue
            page.goto(BASE + route)
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(800)
            for kind, sel in actions:
                if kind == "click":
                    page.locator(sel).first.click()
                    page.wait_for_timeout(500)
                elif kind == "scroll":
                    page.locator(sel).scroll_into_view_if_needed()
            page.wait_for_timeout(wait)
            page.screenshot(path=str(OUT / f"{name}.png"), full_page=False)
            print("captura", name, flush=True)
        b.close()
        if errors:
            print("ERRORES:", *errors[:20], sep="\n")


if __name__ == "__main__":
    main()
