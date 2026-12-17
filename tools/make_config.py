"""Build the proxy configuration with the servers and metadata services added on 2026-12-06.

    python make_config.py CURRENT.json NEW_SERVER.json [NEW_LOCAL.json]

Reads the configuration as it is on the server, applies the additions (each one tried by hand
that day: see tools/scan_seedlinks.py and tools/check_fdsn.py) and writes the server version,
plus a local trial version (dashboard and native protocol on 127.0.0.1 only) when a third
path is given.
"""
import copy
import json
import sys

current = json.load(open(sys.argv[1], encoding="utf-8"))
config = copy.deepcopy(current)

# --- SeedLink servers -------------------------------------------------------
links = config["seedlink"]
for link in links:
    if link["host"] == "eida.ethz.ch":                  # the address changed years ago; this one answers
        link["host"] = "seedlink.ethz.ch"


def add_after(name_of: str | None, new: dict) -> None:
    if any(link["host"] == new["host"] for link in links):
        return
    if name_of is None:
        links.insert(0, new)
        return
    index = next(i for i, link in enumerate(links) if link["name"] == name_of)
    links.insert(index + 1, new)


# where a server is listed decides who serves a station that two of them have: a regional
# server goes before the general one of its region, and after the one that should keep it
add_after(None, {"name": "SED ETH Zurich", "host": "seedlink.ethz.ch", "port": 18000}) if not any(
    link["host"] == "seedlink.ethz.ch" for link in links) else None
add_after("IPGP (France)", {"name": "Croatia (Zagreb)", "host": "fdsn.potres.hr", "port": 18000})
add_after("SNAC NOA (Greece)", {"name": "NOA Seismo-Lab (Greece)", "host": "seismolab.gein.noa.gr", "port": 18000})
add_after("RSIS (Brazil)", {"name": "USP Sao Paulo (Brazil)", "host": "seisrequest.iag.usp.br", "port": 18000})
add_after("Unical (Italy)", {"name": "OTRIONS (Italy)", "host": "otrions.uniba.it", "port": 18000})

# --- metadata services ------------------------------------------------------
services = config["inventory"]["sources"]
known = {service["url"] for service in services}
for service in (
        {"url": "https://eida.ethz.ch/fdsnws/station/1/", "networks": ["CH", "S", "G2", "8D", "1I", "9S", "5A", "C2"]},
        {"url": "https://ws.icgc.cat/fdsnws/station/1/", "networks": ["CA", "EB"]},
        {"url": "https://eida-sc3.infp.ro/fdsnws/station/1/", "networks": ["RO"]},
        {"url": "https://webservices.ingv.it/fdsnws/station/1/", "networks": ["OT", "IY", "OX", "IX", "GU", "IV", "MN"]},
        {"url": "http://fdsn.potres.hr/fdsnws/station/1/", "networks": ["CR", "HU", "ME", "NN"]},
        {"url": "http://rsbr.iag.usp.br/fdsnws/station/1/", "networks": ["NB", "BL", "ON", "BR"]},
        {"url": "http://seisrequest.iag.usp.br/fdsnws/station/1/", "networks": ["NB", "BL", "ON", "BR"]},
        {"url": "https://eida.koeri.boun.edu.tr/fdsnws/station/1/", "networks": ["KO", "TU"]},
        {"url": "https://eida.bgs.ac.uk/fdsnws/station/1/", "networks": ["GB"]},
        {"url": "https://eida.geo.uib.no/fdsnws/station/1/", "networks": ["NS", "NO"]},
        {"url": "https://fdsnws.sismologia.ign.es/fdsnws/station/1/", "networks": ["ES", "PM"]},
        {"url": "https://ayiti.unice.fr/ayiti-seismes/fdsnws/station/1/", "networks": ["HY"]},
):
    if service["url"] not in known:
        services.append(service)

json.dump(config, open(sys.argv[2], "w", encoding="utf-8"), indent=2, ensure_ascii=False)
open(sys.argv[2], "a", encoding="utf-8").write("\n")

local = copy.deepcopy(config)
local["listen"]["host"] = "127.0.0.1"
local["http"]["host"] = "127.0.0.1"
json.dump(local, open(sys.argv[3], "w", encoding="utf-8"), indent=2, ensure_ascii=False)
open(sys.argv[3], "a", encoding="utf-8").write("\n")

print(f"seedlink servers: {len(current['seedlink'])} -> {len(config['seedlink'])}; "
      f"metadata services: {len(current['inventory']['sources'])} -> {len(services)}")
for link in config["seedlink"]:
    old = [s for s in current["seedlink"] if s["name"] == link["name"]]
    if not old:
        print("   added", link["name"], link["host"])
    elif old[0] != link:
        print("   changed", link["name"], old[0]["host"], "->", link["host"])
