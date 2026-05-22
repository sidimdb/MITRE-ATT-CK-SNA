"""
MITRE ATT&CK Sosyal Ag Analizi
End-to-end script: data -> graph -> metrics -> centrality -> communities -> viz -> robustness.
Outputs figures to ../figures and tables to ../data.
"""
import json, os, warnings
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import community as community_louvain  # python-louvain

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 11})

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# --------------------------------------------------------------------------
# 1. VERI YUKLEME
# --------------------------------------------------------------------------
print("[1] STIX dosyasi yukleniyor...")
with open(os.path.join(DATA, "enterprise-attack.json"), encoding="utf-8") as f:
    bundle = json.load(f)
objects = bundle["objects"]
print(f"    Toplam STIX nesnesi: {len(objects)}")

# Ilgi duydugumuz nesne tipleri
NODE_TYPES = {"intrusion-set", "attack-pattern", "malware", "tool"}
TYPE_LABEL = {
    "intrusion-set": "APT Grubu",
    "attack-pattern": "Teknik",
    "malware": "Zararli Yazilim",
    "tool": "Arac",
}

# id -> obj sozlugu
by_id = {o["id"]: o for o in objects}

# Revoke edilmis veya devre disi nesneleri at
def is_active(o):
    return not o.get("revoked", False) and not o.get("x_mitre_deprecated", False)

# Node havuzu
nodes_meta = {}
for o in objects:
    if o["type"] in NODE_TYPES and is_active(o):
        # MITRE ID (T1059, G0007 vb.)
        mitre_id = None
        for ref in o.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                mitre_id = ref.get("external_id")
                break
        nodes_meta[o["id"]] = {
            "name": o.get("name", "?"),
            "type": o["type"],
            "mitre_id": mitre_id or o["id"][:8],
            "label": f"{o.get('name','?')} ({mitre_id or ''})".strip(),
        }

print(f"    Aktif dugum adayi: {len(nodes_meta)}")
type_counts = Counter(v["type"] for v in nodes_meta.values())
for t, c in type_counts.items():
    print(f"      {TYPE_LABEL[t]:<18}: {c}")

# --------------------------------------------------------------------------
# 2. KENAR LISTESI ('uses' iliskileri uzerinden)
# --------------------------------------------------------------------------
print("\n[2] Kenarlar olusturuluyor (relationship_type='uses')...")
edge_rows = []
for o in objects:
    if o["type"] != "relationship":
        continue
    if o.get("relationship_type") != "uses":
        continue
    if not is_active(o):
        continue
    src, tgt = o.get("source_ref"), o.get("target_ref")
    if src in nodes_meta and tgt in nodes_meta:
        edge_rows.append((src, tgt))

print(f"    Toplam 'uses' kenari (filtrelenmis): {len(edge_rows)}")

# Yonsuz analiz icin paralel olusturma: bazi metrikler yonsuz daha anlamli;
# rubrikte hem yonlu metrikler (PageRank) hem genel olcutler isteniyor.
# Stratejimiz: ana grafi DiGraph olarak insa edip, gerektiginde to_undirected() kullanmak.
G = nx.DiGraph()
for nid, meta in nodes_meta.items():
    G.add_node(nid, **meta)
for s, t in edge_rows:
    if G.has_edge(s, t):
        G[s][t]["weight"] += 1
    else:
        G.add_edge(s, t, weight=1)

# Yalniz dugumleri at (hicbir kullanim iliskisinde olmayan)
isolates = list(nx.isolates(G))
G.remove_nodes_from(isolates)
print(f"    Yalniz dugum atildi: {len(isolates)}")
print(f"    Final dugum sayisi : {G.number_of_nodes()}")
print(f"    Final kenar sayisi : {G.number_of_edges()}")

# Dugum / kenar listelerini diske yaz (rubric: 'dugum listesi, kenar listesi')
nodes_df = pd.DataFrame([
    {"node_id": n, **G.nodes[n]} for n in G.nodes
])
nodes_df.to_csv(os.path.join(DATA, "node_list.csv"), index=False, encoding="utf-8")

edges_df = pd.DataFrame([
    {"source": u, "source_name": G.nodes[u]["name"],
     "target": v, "target_name": G.nodes[v]["name"],
     "weight": d["weight"]}
    for u, v, d in G.edges(data=True)
])
edges_df.to_csv(os.path.join(DATA, "edge_list.csv"), index=False, encoding="utf-8")
print("    node_list.csv ve edge_list.csv yazildi.")

# --------------------------------------------------------------------------
# 3. TEMEL AG OLCUTLERI
# --------------------------------------------------------------------------
print("\n[3] Temel ag olcutleri hesaplaniyor...")
U = G.to_undirected()  # bazi olcutler icin yonsuz versiyon

basic = {
    "Dugum sayisi (|V|)": G.number_of_nodes(),
    "Kenar sayisi (|E|, yonlu)": G.number_of_edges(),
    "Kenar sayisi (yonsuz)": U.number_of_edges(),
    "Yogunluk (yonlu)": nx.density(G),
    "Yogunluk (yonsuz)": nx.density(U),
    "Ortalama derece (yonsuz)": sum(dict(U.degree()).values()) / U.number_of_nodes(),
    "Ortalama in-degree": sum(dict(G.in_degree()).values()) / G.number_of_nodes(),
    "Ortalama out-degree": sum(dict(G.out_degree()).values()) / G.number_of_nodes(),
    "Ortalama kumeleme katsayisi": nx.average_clustering(U),
    "Baglanti bilesen sayisi (yonsuz)": nx.number_connected_components(U),
}

# En buyuk baglanti bilesen
largest_cc = max(nx.connected_components(U), key=len)
U_lcc = U.subgraph(largest_cc).copy()
basic["En buyuk bilesen dugum sayisi"] = U_lcc.number_of_nodes()
basic["En buyuk bilesen orani"] = U_lcc.number_of_nodes() / U.number_of_nodes()

# Cap (sadece en buyuk bilesen uzerinde anlamli)
print("    Cap hesaplaniyor (en buyuk bilesen uzerinde)...")
basic["Cap (en buyuk bilesen)"] = nx.diameter(U_lcc)
basic["Ortalama en kisa yol (en buyuk bilesen)"] = nx.average_shortest_path_length(U_lcc)

basic_df = pd.DataFrame([(k, v) for k, v in basic.items()], columns=["Olcut", "Deger"])
basic_df.to_csv(os.path.join(DATA, "basic_metrics.csv"), index=False, encoding="utf-8")
print(basic_df.to_string(index=False))

# Derece dagilimi grafigi
degrees = [d for _, d in U.degree()]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(degrees, bins=60, color="#1f77b4", edgecolor="black")
axes[0].set_title("Derece Dagilimi (Lineer Olcek)")
axes[0].set_xlabel("Derece (k)")
axes[0].set_ylabel("Dugum sayisi")
axes[0].grid(alpha=0.3)

deg_counts = Counter(degrees)
xs = sorted(deg_counts.keys())
ys = [deg_counts[x] for x in xs]
axes[1].scatter(xs, ys, s=18, color="#d62728")
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_title("Derece Dagilimi (Log-Log)  -  Olcekten Bagimsiz Aga Isaret")
axes[1].set_xlabel("Derece k (log)")
axes[1].set_ylabel("P(k) (log)")
axes[1].grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig_degree_distribution.png"), bbox_inches="tight")
plt.close()
print("    fig_degree_distribution.png kaydedildi.")

# --------------------------------------------------------------------------
# 4. MERKEZILIK ANALIZI (4+ olcut, her birinin top-5'i)
# --------------------------------------------------------------------------
print("\n[4] Merkezilik olcutleri hesaplaniyor...")

deg_c = nx.degree_centrality(U)
print("    degree OK")
bet_c = nx.betweenness_centrality(U, k=min(500, U.number_of_nodes()), seed=42, weight=None)
print("    betweenness OK (k-sampled)")
clo_c = nx.closeness_centrality(U_lcc)  # closeness icin baglanti onemli
print("    closeness OK")
eig_c = nx.eigenvector_centrality_numpy(U_lcc)
print("    eigenvector OK")
pr = nx.pagerank(G, alpha=0.85, weight="weight")
print("    pagerank OK")

def top5(c_dict):
    items = sorted(c_dict.items(), key=lambda x: -x[1])[:5]
    rows = []
    for nid, val in items:
        meta = G.nodes[nid] if nid in G.nodes else {"name": "?", "type": "?", "mitre_id": "?"}
        rows.append({
            "MITRE_ID": meta.get("mitre_id"),
            "Ad": meta.get("name"),
            "Tip": TYPE_LABEL.get(meta.get("type"), meta.get("type")),
            "Deger": round(val, 5),
        })
    return pd.DataFrame(rows)

centrality_tables = {
    "Degree Centrality":      top5(deg_c),
    "Betweenness Centrality": top5(bet_c),
    "Closeness Centrality":   top5(clo_c),
    "Eigenvector Centrality": top5(eig_c),
    "PageRank":               top5(pr),
}
for k, v in centrality_tables.items():
    safe = k.replace(" ", "_").lower()
    v.to_csv(os.path.join(DATA, f"top5_{safe}.csv"), index=False, encoding="utf-8")
    print(f"\n    --- TOP 5 / {k} ---")
    print(v.to_string(index=False))

# Tum dugumler icin merkezilik tablosu (PageRank dahil) - rapor ekleri icin
full_c = pd.DataFrame({
    "node_id": list(G.nodes),
    "name": [G.nodes[n]["name"] for n in G.nodes],
    "type": [TYPE_LABEL.get(G.nodes[n]["type"], "?") for n in G.nodes],
    "mitre_id": [G.nodes[n]["mitre_id"] for n in G.nodes],
    "degree": [deg_c.get(n, 0) for n in G.nodes],
    "betweenness": [bet_c.get(n, 0) for n in G.nodes],
    "closeness": [clo_c.get(n, 0) for n in G.nodes],
    "eigenvector": [eig_c.get(n, 0) for n in G.nodes],
    "pagerank": [pr.get(n, 0) for n in G.nodes],
}).sort_values("pagerank", ascending=False)
full_c.to_csv(os.path.join(DATA, "centrality_all.csv"), index=False, encoding="utf-8")

# --------------------------------------------------------------------------
# 5. TOPLULUK ANALIZI (Louvain)
# --------------------------------------------------------------------------
print("\n[5] Louvain ile topluluk tespiti...")
# Louvain yonsuz graf bekler
partition = community_louvain.best_partition(U_lcc, random_state=42, weight="weight")
modularity = community_louvain.modularity(partition, U_lcc, weight="weight")
n_comms = len(set(partition.values()))
print(f"    Bulunan topluluk sayisi: {n_comms}")
print(f"    Modularity skoru        : {modularity:.4f}")

comm_sizes = Counter(partition.values()).most_common()
print("    En buyuk 5 topluluk boyutu:", comm_sizes[:5])

# Her topluluk icin: tipik uyeler + tip dagilimi
comm_summary = []
for cid, size in comm_sizes:
    members = [n for n, c in partition.items() if c == cid]
    types = Counter(G.nodes[n]["type"] for n in members)
    # En yuksek dereceli 3 dugum (topluluk icindeki temsilciler)
    top_members = sorted(members, key=lambda n: -U.degree(n))[:5]
    top_member_str = "; ".join(
        f"{G.nodes[n]['name']} [{TYPE_LABEL[G.nodes[n]['type']]}]" for n in top_members
    )
    comm_summary.append({
        "topluluk_id": cid,
        "boyut": size,
        "tip_dagilimi": dict(types),
        "temsilci_dugumler": top_member_str,
    })
pd.DataFrame(comm_summary).to_csv(
    os.path.join(DATA, "communities_summary.csv"), index=False, encoding="utf-8"
)

# --------------------------------------------------------------------------
# 6. GORSELLESTIRME
# --------------------------------------------------------------------------
print("\n[6] Gorseller hazirlaniyor...")

# Yerlesim (spring) - daha buyuk k => daha yayilmis
print("    Spring layout hesaplaniyor (uzun surebilir)...")
pos = nx.spring_layout(U_lcc, k=0.55, iterations=80, seed=42, weight="weight")

TYPE_COLOR = {
    "intrusion-set":  "#e41a1c",  # APT - kirmizi
    "attack-pattern": "#377eb8",  # Teknik - mavi
    "malware":        "#4daf4a",  # Zararli yazilim - yesil
    "tool":           "#ff7f00",  # Arac - turuncu
}

# --- FIG A: Genel ag, dugum tipine gore renkli ---
fig, ax = plt.subplots(figsize=(22, 16))
node_colors = [TYPE_COLOR[G.nodes[n]["type"]] for n in U_lcc.nodes]
node_sizes = [20 + 2 * U_lcc.degree(n) for n in U_lcc.nodes]
nx.draw_networkx_edges(U_lcc, pos, ax=ax, width=0.2, alpha=0.15, edge_color="#888888")
nx.draw_networkx_nodes(U_lcc, pos, ax=ax, node_color=node_colors,
                       node_size=node_sizes, linewidths=0.3, edgecolors="black")
handles = [mpatches.Patch(color=c, label=TYPE_LABEL[t]) for t, c in TYPE_COLOR.items()]
ax.legend(handles=handles, loc="upper right", fontsize=14, frameon=True)
ax.set_title("MITRE ATT&CK Ag Yapisi — Dugum Tipine Gore Renklendirilmis",
             fontsize=18, pad=14)
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig_overview_bytype.png"), bbox_inches="tight")
plt.close()
print("    fig_overview_bytype.png OK")

# --- FIG B: Merkezilik (PageRank) ile boyutlandirilmis + ilk 15 etiketli ---
fig, ax = plt.subplots(figsize=(22, 16))
pr_in_lcc = {n: pr[n] for n in U_lcc.nodes}
pr_max = max(pr_in_lcc.values())
node_sizes_pr = [40 + 8000 * (pr_in_lcc[n] / pr_max) for n in U_lcc.nodes]
nx.draw_networkx_edges(U_lcc, pos, ax=ax, width=0.2, alpha=0.12, edge_color="#888888")
nx.draw_networkx_nodes(U_lcc, pos, ax=ax, node_color=node_colors,
                       node_size=node_sizes_pr, linewidths=0.3, edgecolors="black")
top15 = sorted(pr_in_lcc.items(), key=lambda x: -x[1])[:15]
# Etiketleri dugum konumundan disari dogru ittirelim (oklarla)
import math
center = np.mean(list(pos.values()), axis=0)
for n, _ in top15:
    x, y = pos[n]
    dx, dy = x - center[0], y - center[1]
    norm = math.hypot(dx, dy) or 1.0
    # Disari 0.20 birim it
    off = 0.22
    lx, ly = x + dx / norm * off, y + dy / norm * off
    ax.annotate(
        G.nodes[n]["name"],
        xy=(x, y), xytext=(lx, ly),
        fontsize=12, fontweight="bold",
        ha="center", va="center",
        bbox=dict(facecolor="white", alpha=0.92, edgecolor="black", pad=2, boxstyle="round,pad=0.25"),
        arrowprops=dict(arrowstyle="-", color="black", lw=0.7),
        zorder=20,
    )
ax.legend(handles=handles, loc="upper right", fontsize=14, frameon=True)
ax.set_title("Merkezilik Haritasi — Dugum Boyutu = PageRank (Ilk 15 Etiketli)",
             fontsize=18, pad=14)
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig_centrality_pagerank.png"), bbox_inches="tight")
plt.close()
print("    fig_centrality_pagerank.png OK")

# --- FIG C: Topluluklara gore renklendirilmis ---
# Topluluk-ici cekim guclu, topluluk-arasi cekim zayif olacak sekilde tekrar layout
print("    Topluluk-bilincli layout hesaplaniyor...")
H = U_lcc.copy()
for u, v in H.edges():
    H[u][v]["weight"] = 5.0 if partition[u] == partition[v] else 0.3
pos_c = nx.spring_layout(H, k=0.7, iterations=100, seed=42, weight="weight")

fig, ax = plt.subplots(figsize=(22, 16))
top_comms = [cid for cid, _ in comm_sizes[:20]]
# Daha yuksek kontrastli palette: tab10 + Set1
palette = [plt.get_cmap("tab10")(i) for i in range(10)] + [plt.get_cmap("Set1")(i) for i in range(9)]
comm_color_map = {cid: palette[i % len(palette)] for i, cid in enumerate(top_comms)}
node_colors_c = [comm_color_map.get(partition[n], (0.75, 0.75, 0.75, 1.0)) for n in U_lcc.nodes]
nx.draw_networkx_edges(U_lcc, pos_c, ax=ax, width=0.2, alpha=0.1, edge_color="#888888")
nx.draw_networkx_nodes(U_lcc, pos_c, ax=ax, node_color=node_colors_c,
                       node_size=node_sizes, linewidths=0.4, edgecolors="black")
# Topluluk-bazli legend
legend_handles = []
for cid, size in comm_sizes[:9]:
    color = comm_color_map.get(cid, (0.75, 0.75, 0.75, 1.0))
    legend_handles.append(mpatches.Patch(color=color, label=f"Topluluk {cid}  (n={size})"))
ax.legend(handles=legend_handles, loc="upper right", fontsize=13, frameon=True, title="Topluluklar")
ax.set_title(f"Louvain Topluluklari — {n_comms} Topluluk, Modularity = {modularity:.3f}",
             fontsize=20, pad=16, fontweight="bold")
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig_communities.png"), bbox_inches="tight")
plt.close()
print("    fig_communities.png OK")

# --- FIG D: Sadece APT gruplari arasi 'meta-ag' (ortak teknik kullanimi) ---
# APT-APT projeksiyonu: ayni teknigi/zararli yazilimi kullanan gruplar arasinda kenar
print("    APT-APT projeksiyonu hesaplaniyor...")
apt_nodes = [n for n in G.nodes if G.nodes[n]["type"] == "intrusion-set"]
apt_uses = defaultdict(set)
for a in apt_nodes:
    apt_uses[a] = set(G.successors(a))
G_apt = nx.Graph()
for a in apt_nodes:
    G_apt.add_node(a, name=G.nodes[a]["name"])
apt_list = list(apt_nodes)
for i in range(len(apt_list)):
    for j in range(i+1, len(apt_list)):
        a, b = apt_list[i], apt_list[j]
        shared = apt_uses[a] & apt_uses[b]
        if len(shared) >= 5:  # esik: en az 5 ortak teknik/malware
            G_apt.add_edge(a, b, weight=len(shared))
# Yalniz APT'leri at
G_apt.remove_nodes_from(list(nx.isolates(G_apt)))
print(f"    APT meta-ag: {G_apt.number_of_nodes()} dugum, {G_apt.number_of_edges()} kenar")

if G_apt.number_of_edges() > 0:
    apt_partition = community_louvain.best_partition(G_apt, random_state=42, weight="weight")
    apt_mod = community_louvain.modularity(apt_partition, G_apt, weight="weight")
    apt_comm_sizes = Counter(apt_partition.values()).most_common()
    print(f"    APT meta-ag topluluk sayisi: {len(set(apt_partition.values()))}, "
          f"modularity={apt_mod:.3f}")
    print(f"    APT topluluk boyutlari: {apt_comm_sizes[:8]}")
    # Topluluk-bilincli layout
    H_apt = G_apt.copy()
    for u, v in H_apt.edges():
        base = H_apt[u][v].get("weight", 1)
        H_apt[u][v]["weight"] = base * 6.0 if apt_partition[u] == apt_partition[v] else base * 0.2
    pos_apt = nx.spring_layout(H_apt, k=1.1, iterations=200, seed=42, weight="weight")
    fig, ax = plt.subplots(figsize=(20, 14))
    apt_top_comms = [cid for cid, _ in Counter(apt_partition.values()).most_common(15)]
    apt_color_map = {cid: palette[i % len(palette)] for i, cid in enumerate(apt_top_comms)}
    colors = [apt_color_map.get(apt_partition[n], (0.7, 0.7, 0.7, 1.0)) for n in G_apt.nodes]
    sizes = [80 + 25 * G_apt.degree(n) for n in G_apt.nodes]
    widths = [0.2 + 0.15 * G_apt[u][v]["weight"] for u, v in G_apt.edges]
    nx.draw_networkx_edges(G_apt, pos_apt, ax=ax, width=widths, alpha=0.45, edge_color="#666666")
    nx.draw_networkx_nodes(G_apt, pos_apt, ax=ax, node_color=colors,
                           node_size=sizes, linewidths=0.5, edgecolors="black")
    labels_apt = {n: G.nodes[n]["name"] for n in G_apt.nodes if G_apt.degree(n) >= 6}
    nx.draw_networkx_labels(G_apt, pos_apt, labels=labels_apt, ax=ax, font_size=10,
                            font_weight="bold",
                            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1))
    ax.set_title("APT Gruplari Arasi 'Ortak Teknik' Agi — Louvain ile Renklendirilmis\n"
                 "(Kenar agirlik = paylasilan teknik/zararli yazilim sayisi, esik >=5)",
                 fontsize=16, pad=14)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_apt_meta_network.png"), bbox_inches="tight")
    plt.close()
    print("    fig_apt_meta_network.png OK")

# --------------------------------------------------------------------------
# 7. DAYANIKLILIK ANALIZI
# --------------------------------------------------------------------------
print("\n[7] Dayaniklilik (robustness) analizi...")
def remove_and_measure(G_in, ranking, n_steps=50):
    """Sirayla dugum cikar, en buyuk bilesen oranini olcerek dondur."""
    H = G_in.copy()
    N0 = H.number_of_nodes()
    sizes = []
    for i in range(n_steps):
        if H.number_of_nodes() == 0:
            sizes.append(0); continue
        cc = max(nx.connected_components(H), key=len)
        sizes.append(len(cc) / N0)
        # bir sonraki silinecek dugum
        if i < len(ranking):
            tgt = ranking[i]
            if tgt in H:
                H.remove_node(tgt)
    return sizes

deg_rank = [n for n, _ in sorted(U.degree(), key=lambda x: -x[1])]
bet_rank = [n for n, _ in sorted(bet_c.items(), key=lambda x: -x[1])]
import random
random.seed(42)
rand_rank = list(U.nodes); random.shuffle(rand_rank)

STEPS = 400
sizes_deg = remove_and_measure(U, deg_rank, STEPS)
sizes_bet = remove_and_measure(U, bet_rank, STEPS)
sizes_rnd = remove_and_measure(U, rand_rank, STEPS)

robust_df = pd.DataFrame({
    "adim": list(range(STEPS)),
    "hedefli_degree": sizes_deg,
    "hedefli_betweenness": sizes_bet,
    "rastgele": sizes_rnd,
})
robust_df.to_csv(os.path.join(DATA, "robustness.csv"), index=False)

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(robust_df["adim"], robust_df["hedefli_degree"], marker="o",
        label="Hedefli — En Yuksek Degree", color="#d62728", linewidth=2)
ax.plot(robust_df["adim"], robust_df["hedefli_betweenness"], marker="s",
        label="Hedefli — En Yuksek Betweenness", color="#1f77b4", linewidth=2)
ax.plot(robust_df["adim"], robust_df["rastgele"], marker="^",
        label="Rastgele Dugum Cikarma", color="#2ca02c", linewidth=2)
ax.set_xlabel("Cikarilan Dugum Sayisi")
ax.set_ylabel("En Buyuk Baglanti Bileseninin Orani")
ax.set_title("Ag Dayanikliligi — Hedefli vs. Rastgele Saldiri", fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig_robustness.png"), bbox_inches="tight")
plt.close()
print("    fig_robustness.png OK")

# Ozet rakamlar
for k in [50, 100, 200, 300]:
    if k < STEPS:
        print(f"    {k} dugum cikarildiktan sonra LCC orani:")
        print(f"      Degree-hedefli       : {sizes_deg[k]:.3f}")
        print(f"      Betweenness-hedefli  : {sizes_bet[k]:.3f}")
        print(f"      Rastgele             : {sizes_rnd[k]:.3f}")

# Calisma ozetini bir JSON'da topla (rapor icin)
summary = {
    "basic": {k: (float(v) if isinstance(v, (np.floating, np.integer, int, float)) else v)
              for k, v in basic.items()},
    "n_communities": n_comms,
    "modularity": float(modularity),
    "largest_communities": comm_sizes[:10],
    "robustness_at_steps": {
        str(k): {"degree": sizes_deg[k], "betweenness": sizes_bet[k], "random": sizes_rnd[k]}
        for k in [50, 100, 200, 300] if k < STEPS
    },
}
with open(os.path.join(DATA, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str, ensure_ascii=False)

print("\n[OK] Tum analiz tamamlandi. Ciktilar:")
print(f"  Veriler : {DATA}")
print(f"  Gorseller: {FIG}")
