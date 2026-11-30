"""Monta final/app/apresentacao.html: template.html + modelo.js + dados.json num só arquivo (abre offline).

Uso:  python final/app/exportar.py   (só se os dados mudarem)
      python final/app/montar.py
"""
from pathlib import Path

AQUI = Path(__file__).resolve().parent

html = (AQUI / "template.html").read_text(encoding="utf-8")
html = html.replace("/*MODELO*/", (AQUI / "modelo.js").read_text(encoding="utf-8"))
html = html.replace("/*DADOS*/", (AQUI / "dados.json").read_text(encoding="utf-8").strip())
saida = AQUI / "apresentacao.html"
saida.write_text(html, encoding="utf-8")
print(f"{saida}  ({saida.stat().st_size / 1024:.0f} kB)")
