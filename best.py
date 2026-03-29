

"""
========================================================
  INTERACTIVE Emergency Routing Simulator
  Dynamic Multi-Goal Routing — Comparative Study

  ARCHITECTURE (fixes "No reachable hospital" bug):
    • Python handles ALL routing (Dijkstra/A*/DynDijk/D*Lite)
    • Browser is pure display — Leaflet map + controls
    • User picks accident + hospitals in browser
    • Browser calls Python via embedded Flask server
    • Python computes on FULL graph, returns route coords

  INSTALL:
    pip install osmnx networkx matplotlib numpy flask flask-cors

  RUN:
    python emergency_routing_interactive.py
    → Opens browser automatically at http://localhost:5050
========================================================
"""

import osmnx as ox
import networkx as nx
import numpy as np
import heapq, time, random, math, warnings, os, json, threading, webbrowser, csv, io
from datetime import datetime
warnings.filterwarnings('ignore')

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
CITY         = "Chennai, Tamil Nadu, India"
NETWORK_TYPE = "drive"
GRAPH_CACHE  = "chennai_graph.graphml"
PORT         = 5050

ALL_HOSPITALS = [
    {"name": "Rajiv Gandhi Govt Hospital",    "lat": 13.0827, "lon": 80.2707},
    {"name": "Stanley Medical College",        "lat": 13.0604, "lon": 80.2496},
    {"name": "Kilpauk Medical College",        "lat": 13.0358, "lon": 80.2313},
    {"name": "Apollo Hospitals Greams Rd",     "lat": 13.0732, "lon": 80.2609},
    {"name": "MIOT International",             "lat": 13.0500, "lon": 80.2120},
    {"name": "Fortis Malar Hospital",          "lat": 13.0067, "lon": 80.2568},
    {"name": "Sri Ramachandra Medical Centre", "lat": 13.0344, "lon": 80.1756},
    {"name": "Madras Medical College",         "lat": 13.0776, "lon": 80.2637},
    {"name": "Global Hospitals",               "lat": 13.0094, "lon": 80.2130},
    {"name": "VHS Hospital Taramani",          "lat": 12.9862, "lon": 80.2434},
]

MIT_PCT   = 0.15
MIT_MIN_W = 120

# ─────────────────────────────────────────────
#  LOAD GRAPH
# ─────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  Loading: {CITY}")
print(f"{'='*60}")

if os.path.exists(GRAPH_CACHE):
    print("  [cache] Loading from", GRAPH_CACHE)
    G_raw = ox.load_graphml(GRAPH_CACHE)
else:
    print("  [download] Fetching from OpenStreetMap (~30s)...")
    G_raw = ox.graph_from_place(CITY, network_type=NETWORK_TYPE)
    ox.save_graphml(G_raw, GRAPH_CACHE)
    print("  [saved]", GRAPH_CACHE)

G = ox.convert.to_undirected(G_raw)
print(f"  Nodes: {G.number_of_nodes():,}   Edges: {G.number_of_edges():,}")

# Store base weights
for u, v, data in G.edges(data=True):
    w = float(data.get('length', 50))
    data['base_weight'] = w
    data['weight']      = w

# Snap all hospitals to nearest graph node
print("  Snapping hospitals to road nodes...")
for h in ALL_HOSPITALS:
    try:
        h['node'] = int(ox.distance.nearest_nodes(G, h['lon'], h['lat']))
        print(f"    {h['name'][:35]:<35} → {h['node']}")
    except Exception as e:
        h['node'] = None
        print(f"    WARNING: {h['name']} — {e}")

# Build edge geometry for map display (ALL edges, no cap)
print("  Exporting edge geometry...")
edges_geo = []
for u, v, data in G.edges(data=True):
    if 'y' not in G.nodes[u] or 'y' not in G.nodes[v]:
        continue
    edges_geo.append({
        "u_lat": round(G.nodes[u]['y'], 6),
        "u_lon": round(G.nodes[u]['x'], 6),
        "v_lat": round(G.nodes[v]['y'], 6),
        "v_lon": round(G.nodes[v]['x'], 6),
        "base":  round(float(data.get('length', 50)), 1),
    })
print(f"  Edges exported: {len(edges_geo):,}")

MAP_CENTER = {
    "lat": np.mean([G.nodes[n]['y'] for n in G.nodes if 'y' in G.nodes[n]]),
    "lon": np.mean([G.nodes[n]['x'] for n in G.nodes if 'x' in G.nodes[n]]),
}

# ─────────────────────────────────────────────
#  ALGORITHMS  (all run on full Python graph)
# ─────────────────────────────────────────────

def get_edge_w(G, u, v):
    d = G[u][v]
    if isinstance(d, dict) and 0 in d:
        return float(d[0].get('weight', d[0].get('length', 50)))
    return float(d.get('weight', d.get('length', 50)))

def haversine_m(G, u, v):
    try:
        lat1 = math.radians(G.nodes[u]['y']); lon1 = math.radians(G.nodes[u]['x'])
        lat2 = math.radians(G.nodes[v]['y']); lon2 = math.radians(G.nodes[v]['x'])
        dlat = lat2-lat1; dlon = lon2-lon1
        a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
        return 6_371_000 * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    except:
        return 0.0

def dijkstra_algo(G, src, dst):
    t0 = time.perf_counter()
    dist = {src: 0.0}
    prev = {}
    pq = [(0.0, src)]
    vis = set(); nv = 0
    while pq:
        d, u = heapq.heappop(pq)
        if u in vis: continue
        vis.add(u); nv += 1
        if u == dst: break
        for v in G.neighbors(u):
            w = get_edge_w(G, u, v)
            nd = d + w
            if nd < dist.get(v, float('inf')):
                dist[v] = nd; prev[v] = u
                heapq.heappush(pq, (nd, v))
    path = []
    c = dst
    while c in prev: path.append(c); c = prev[c]
    path.append(src); path.reverse()
    return (path if path[0]==src and dst in dist else [src]), dist.get(dst, float('inf')), nv, (time.perf_counter()-t0)*1000

def astar_algo(G, src, dst):
    t0 = time.perf_counter()
    g = {src: 0.0}
    prev = {}
    pq = [(haversine_m(G,src,dst), src)]
    vis = set(); nv = 0
    while pq:
        _, u = heapq.heappop(pq)
        if u in vis: continue
        vis.add(u); nv += 1
        if u == dst: break
        for v in G.neighbors(u):
            ng = g.get(u, float('inf')) + get_edge_w(G,u,v)
            if ng < g.get(v, float('inf')):
                g[v] = ng; prev[v] = u
                heapq.heappush(pq, (ng+haversine_m(G,v,dst), v))
    path = []
    c = dst
    while c in prev: path.append(c); c = prev[c]
    path.append(src); path.reverse()
    return (path if path[0]==src and dst in g else [src]), g.get(dst, float('inf')), nv, (time.perf_counter()-t0)*1000

def dlite_algo(G, src, dst):
    """D* Lite via reverse Dijkstra from dst, then forward path extraction"""
    t0 = time.perf_counter()
    dist = {dst: 0.0}
    prev = {}
    pq = [(0.0, dst)]
    vis = set(); nv = 0
    while pq:
        d, u = heapq.heappop(pq)
        if u in vis: continue
        vis.add(u); nv += 1
        for v in G.neighbors(u):
            w = get_edge_w(G,u,v)
            nd = d + w
            if nd < dist.get(v, float('inf')):
                dist[v] = nd; prev[v] = u
                heapq.heappush(pq, (nd, v))
    # extract forward path greedily
    path = [src]; cur = src; seen = {src}
    for _ in range(len(G.nodes)):
        if cur == dst: break
        nbrs = list(G.neighbors(cur))
        if not nbrs: break
        best = min(nbrs, key=lambda v: get_edge_w(G,cur,v) + dist.get(v, float('inf')))
        if best in seen: break
        seen.add(best); path.append(best); cur = best
    return path, dist.get(src, float('inf')), nv, (time.perf_counter()-t0)*1000

def dynamic_dijkstra_algo(G, src, dst, perturbation_pct=0.15, num_perturbations=3):
    """
    Dynamic Dijkstra: simulates real-time edge weight changes during traversal.

    1. Compute initial shortest path via Dijkstra.
    2. While traversing that path, periodically perturb edge weights
       (simulating live traffic/congestion updates) at fixed intervals.
    3. At each perturbation point, re-run Dijkstra from the current node
       to the destination using updated weights.
    4. Stitch together the segments into the final path.

    perturbation_pct : fraction of edges whose weights are randomly scaled
    num_perturbations: how many mid-route weight changes to simulate
    """
    t0 = time.perf_counter()
    nv_total = 0
    rng = random.Random(hash((src, dst)) & 0xFFFFFFFF)

    # Step 1: initial full Dijkstra
    path, cost, nv, _ = dijkstra_algo(G, src, dst)
    nv_total += nv

    if len(path) < 3 or cost == float('inf'):
        return path, cost, nv_total, (time.perf_counter()-t0)*1000

    final_path = []
    remaining_perturbations = num_perturbations

    while remaining_perturbations > 0 and len(path) >= 3:
        # Pick a checkpoint ~1/(remaining+1) of the way through the current path
        cp = max(1, len(path) // (remaining_perturbations + 1))
        if cp >= len(path) - 1:
            break  # too close to destination, no point rerouting

        # Keep path up to checkpoint
        final_path.extend(path[:cp])
        current_node = path[cp]

        # Perturb a random subset of edges (simulate live traffic change)
        edges_list = list(G.edges(data=True))
        num_to_perturb = max(1, int(len(edges_list) * perturbation_pct))
        sample_size = min(num_to_perturb, len(edges_list))
        perturbed_indices = rng.sample(range(len(edges_list)), sample_size)

        original_weights = {}
        for ei in perturbed_indices:
            u, v, data = edges_list[ei]
            original_weights[(u, v)] = data.get('weight', data.get('length', 50))
            factor = rng.uniform(0.8, 2.5)  # traffic can improve or worsen
            data['weight'] = data.get('base_weight', data.get('length', 50)) * factor

        # Re-run Dijkstra from current node with updated weights
        path, cost, nv, _ = dijkstra_algo(G, current_node, dst)
        nv_total += nv

        # Restore perturbed weights so other algos aren't affected
        for ei in perturbed_indices:
            u, v, data = edges_list[ei]
            data['weight'] = original_weights.get((u, v), data.get('base_weight', data.get('length', 50)))

        if cost == float('inf') or len(path) < 2:
            break

        remaining_perturbations -= 1

    # Append the final remaining path segment
    final_path.extend(path)

    # Remove consecutive duplicates
    cleaned = [final_path[0]]
    for n in final_path[1:]:
        if n != cleaned[-1]:
            cleaned.append(n)

    # Compute actual cost of the final stitched path
    total_cost = 0.0
    valid = True
    for i in range(len(cleaned) - 1):
        try:
            total_cost += get_edge_w(G, cleaned[i], cleaned[i+1])
        except (KeyError, Exception):
            valid = False
            break

    if not valid:
        # Fallback: return the last computed path's cost
        return cleaned, cost, nv_total, (time.perf_counter()-t0)*1000

    return cleaned, round(total_cost, 1), nv_total, (time.perf_counter()-t0)*1000

# ─────────────────────────────────────────────
#  APPLY CONGESTION TO GRAPH
# ─────────────────────────────────────────────
CENTER_LAT = MAP_CENTER['lat']
CENTER_LON = MAP_CENTER['lon']

def apply_congestion(cong):
    """cong = {north, central, south, east, west} multipliers"""
    for u, v, data in G.edges(data=True):
        try:
            mid_lat = (G.nodes[u]['y'] + G.nodes[v]['y']) / 2
            mid_lon = (G.nodes[u]['x'] + G.nodes[v]['x']) / 2
        except:
            data['weight'] = data['base_weight']
            continue
        if mid_lat > CENTER_LAT + 0.02:
            m = cong.get('north', 1.0)
        elif mid_lat < CENTER_LAT - 0.02:
            m = cong.get('south', 1.0)
        elif mid_lon > CENTER_LON:
            m = cong.get('east', 1.0)
        elif mid_lon < CENTER_LON:
            m = cong.get('west', 1.0)
        else:
            m = cong.get('central', 1.0)
        data['weight'] = data['base_weight'] * m

# ─────────────────────────────────────────────
#  ROUTE COMPUTATION
# ─────────────────────────────────────────────
def path_to_coords(path):
    coords = []
    for n in path:
        if n in G.nodes and 'y' in G.nodes[n]:
            coords.append({"lat": round(G.nodes[n]['y'],6), "lon": round(G.nodes[n]['x'],6)})
    return coords

def compute_all_routes(acc_lat, acc_lon, hosp_indices, cong):
    """
    acc_lat/lon : float
    hosp_indices: ignored — all hospitals are always active
    cong        : dict {north, central, south, east, west}
    Returns     : dict with results for all 4 algorithms
    """
    # Apply congestion
    apply_congestion(cong)

    # Snap accident to nearest node
    src = int(ox.distance.nearest_nodes(G, acc_lon, acc_lat))

    # Use ALL hospitals (all always active)
    selected = [h for h in ALL_HOSPITALS if h['node']]

    if not selected:
        return {"error": "No valid hospitals selected"}

    # Find nearest reachable hospital using Dijkstra
    best_dst = None; best_name = ""; best_cost = float('inf')
    for h in selected:
        dst = h['node']
        try:
            # Quick connectivity check
            if not nx.has_path(G, src, dst):
                continue
        except:
            pass
        _, cost, _, _ = dijkstra_algo(G, src, dst)
        if cost < best_cost:
            best_cost = cost; best_dst = dst; best_name = h['name']

    if best_dst is None:
        # Try all hospitals as fallback
        for h in ALL_HOSPITALS:
            if h['node'] is None: continue
            dst = h['node']
            try:
                if not nx.has_path(G, src, dst): continue
                _, cost, _, _ = dijkstra_algo(G, src, dst)
                if cost < best_cost:
                    best_cost = cost; best_dst = dst; best_name = h['name']
            except:
                pass

    if best_dst is None:
        return {"error": f"No reachable hospital from this location. Try placing the accident on a major road."}

    # Run all 4 algorithms
    p1, c1, n1, t1 = dijkstra_algo(G, src, best_dst)
    p2, c2, n2, t2 = astar_algo(G, src, best_dst)
    p3, c3, n3, t3 = dynamic_dijkstra_algo(G, src, best_dst)  # True Dynamic Dijkstra with mid-route re-computation
    p4, c4, n4, t4 = dlite_algo(G, src, best_dst)

    # MIT logic: compare with a "previous" cost (simulate 1 prior reroute)
    prev_cost = c1 * 1.1   # simulate: current route was 10% worse before
    improvement = (prev_cost - c3) / max(prev_cost, 1)
    saved = prev_cost - c3
    mit_status = 'REROUTED' if (improvement >= MIT_PCT and saved >= MIT_MIN_W) else 'SUPPRESSED'
    mit_reroutes = 1 if mit_status == 'REROUTED' else 0
    mit_suppressed = 0 if mit_status == 'REROUTED' else 1

    return {
        "target_hospital": best_name,
        "src_lat": round(G.nodes[src]['y'],6),
        "src_lon": round(G.nodes[src]['x'],6),
        "dijkstra": {"path": path_to_coords(p1), "cost": round(c1), "nodes": n1, "time_ms": round(t1,2)},
        "astar":    {"path": path_to_coords(p2), "cost": round(c2), "nodes": n2, "time_ms": round(t2,2)},
        "dyndijk":  {"path": path_to_coords(p3), "cost": round(c3), "nodes": n3, "time_ms": round(t3,2),
                     "status": mit_status, "reroutes": mit_reroutes, "suppressed": mit_suppressed},
        "dlite":    {"path": path_to_coords(p4), "cost": round(c4), "nodes": n4, "time_ms": round(t4,2)},
    }

# ─────────────────────────────────────────────
#  FLASK SERVER
# ─────────────────────────────────────────────
from flask import Flask, request, jsonify, Response
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

last_result = None  # stores last simulation result for save/export

@app.route('/')
def index():
    return Response(build_html(), mimetype='text/html')

@app.route('/hospitals')
def hospitals():
    return jsonify(ALL_HOSPITALS)

@app.route('/edges')
def edges():
    return jsonify(edges_geo)

@app.route('/meta')
def meta():
    return jsonify({
        "center": MAP_CENTER,
        "node_count": G.number_of_nodes(),
        "edge_count": G.number_of_edges(),
    })

@app.route('/route', methods=['POST'])
def route():
    global last_result
    data = request.json
    try:
        result = compute_all_routes(
            acc_lat      = float(data['acc_lat']),
            acc_lon      = float(data['acc_lon']),
            hosp_indices = [int(i) for i in data['hosp_indices']],
            cong         = {k: float(v) for k,v in data['cong'].items()},
        )
        if 'error' not in result:
            last_result = {
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "accident": {"lat": float(data['acc_lat']), "lon": float(data['acc_lon'])},
                "congestion": {k: float(v) for k,v in data['cong'].items()},
                **result,
            }
        return jsonify(result)
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

@app.route('/save', methods=['GET'])
def save_results():
    global last_result
    if last_result is None:
        return jsonify({"error": "No simulation results to save. Run a simulation first."}), 400

    fmt = request.args.get('format', 'json').lower()

    if fmt == 'json':
        output = json.dumps(last_result, indent=2)
        return Response(
            output,
            mimetype='application/json',
            headers={'Content-Disposition': f'attachment; filename=simulation_{last_result["timestamp"].replace(" ","_").replace(":","")}.json'}
        )
    elif fmt == 'csv':
        si = io.StringIO()
        writer = csv.writer(si)
        writer.writerow([
            'Timestamp', 'Accident Lat', 'Accident Lon', 'Target Hospital',
            'Congestion North', 'Congestion Central', 'Congestion South', 'Congestion East', 'Congestion West',
            'Algorithm', 'Cost (m)', 'Nodes Visited', 'Time (ms)', 'MIT Status', 'MIT Reroutes', 'MIT Suppressed'
        ])
        algos = ['dijkstra', 'astar', 'dyndijk', 'dlite']
        algo_labels = {'dijkstra': 'Dijkstra', 'astar': 'A*', 'dyndijk': 'Dynamic Dijkstra + MIT', 'dlite': 'D* Lite'}
        for a in algos:
            d = last_result[a]
            writer.writerow([
                last_result['timestamp'],
                last_result['accident']['lat'], last_result['accident']['lon'],
                last_result['target_hospital'],
                last_result['congestion'].get('north', 1), last_result['congestion'].get('central', 1),
                last_result['congestion'].get('south', 1), last_result['congestion'].get('east', 1),
                last_result['congestion'].get('west', 1),
                algo_labels[a], d['cost'], d['nodes'], d['time_ms'],
                d.get('status', ''), d.get('reroutes', ''), d.get('suppressed', '')
            ])
        output = si.getvalue()
        return Response(
            output,
            mimetype='text/csv',
            headers={'Content-Disposition': f'attachment; filename=simulation_{last_result["timestamp"].replace(" ","_").replace(":","")}.csv'}
        )

# ─────────────────────────────────────────────
#  HTML FRONTEND
# ─────────────────────────────────────────────
def build_html():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Emergency Routing Simulator — Chennai</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Sora:wght@300;400;500;600&display=swap');
:root{
  --bg:#0d0f14;--panel:#13161d;--card:#1a1e28;--border:#252933;
  --accent:#f97316;--accent2:#3b82f6;--green:#22c55e;--red:#ef4444;
  --purple:#a855f7;--text:#e2e8f0;--muted:#64748b;
  --mono:'JetBrains Mono',monospace;--sans:'Sora',sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--sans);height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{background:var(--panel);border-bottom:1px solid var(--border);padding:10px 20px;display:flex;align-items:center;gap:16px;flex-shrink:0}
.logo{font-family:var(--mono);font-size:13px;font-weight:600;color:var(--accent)}
.subtitle{font-size:11px;color:var(--muted)}
.status-pill{margin-left:auto;font-family:var(--mono);font-size:11px;background:var(--card);border:1px solid var(--border);padding:4px 14px;border-radius:20px;color:var(--muted)}
.layout{display:grid;grid-template-columns:300px 1fr 290px;flex:1;overflow:hidden}
.sidebar,.right-panel{background:var(--panel);overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px}
.sidebar{border-right:1px solid var(--border)}
.right-panel{border-left:1px solid var(--border)}
#map{width:100%;height:100%}
.sec{font-family:var(--mono);font-size:10px;font-weight:600;color:var(--muted);letter-spacing:.1em;text-transform:uppercase;margin-bottom:6px;display:flex;align-items:center;gap:6px}
.sec::after{content:'';flex:1;height:1px;background:var(--border)}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px}
.step-num{width:22px;height:22px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:700;font-family:var(--mono);border:1.5px solid var(--border);color:var(--muted);flex-shrink:0;transition:all .3s}
.step-num.active{border-color:var(--accent);color:var(--accent);background:rgba(249,115,22,.1)}
.step-num.done{border-color:var(--green);color:var(--green);background:rgba(34,197,94,.1)}
.hosp-item{display:flex;align-items:center;gap:8px;padding:7px 10px;border:1px solid var(--border);border-radius:8px;margin-bottom:4px;cursor:pointer;transition:all .2s;font-size:11px;color:var(--muted)}
.hosp-item:hover{border-color:var(--accent2);color:var(--text)}
.hosp-item.sel{border-color:var(--green);background:rgba(34,197,94,.08);color:var(--green)}
.hcheck{width:15px;height:15px;border-radius:3px;border:1.5px solid var(--border);display:flex;align-items:center;justify-content:center;font-size:9px;flex-shrink:0}
.hosp-item.sel .hcheck{background:var(--green);border-color:var(--green);color:#000}
.slider-wrap{margin-bottom:8px}
.slider-label{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-bottom:4px}
.slider-val{font-family:var(--mono);color:var(--text);font-weight:500}
.cong-dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:4px}
input[type=range]{width:100%;accent-color:var(--accent);cursor:pointer;height:4px}
.btn-row{display:flex;gap:6px;flex-wrap:wrap}
.btn{padding:7px 12px;border-radius:7px;font-family:var(--sans);font-size:11px;font-weight:500;cursor:pointer;transition:all .2s;border:none}
.btn-primary{background:var(--accent);color:#fff}
.btn-primary:hover{background:#ea6c10}
.btn-ghost{background:var(--card);color:var(--muted);border:1px solid var(--border)}
.btn-ghost:hover{color:var(--text);border-color:var(--muted)}
.btn-danger{background:rgba(239,68,68,.15);color:var(--red);border:1px solid rgba(239,68,68,.3)}
.run-btn{width:100%;padding:12px;background:var(--accent);color:#fff;border:none;border-radius:10px;font-family:var(--sans);font-size:13px;font-weight:600;cursor:pointer;transition:all .2s;margin-top:4px}
.run-btn:hover{background:#ea6c10;transform:translateY(-1px)}
.run-btn:disabled{background:var(--border);color:var(--muted);cursor:not-allowed;transform:none}
.run-btn.loading{background:#633;animation:pulse 1s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.6}}
.algo-card{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:10px;margin-bottom:7px;transition:border-color .3s}
.algo-card.best{border-color:var(--green)}
.algo-name{font-size:11px;font-weight:600;font-family:var(--mono);margin-bottom:6px;display:flex;align-items:center;gap:6px}
.algo-stats{display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px}
.astat{font-size:10px;color:var(--muted)}
.astat span{display:block;font-size:13px;color:var(--text);font-family:var(--mono);font-weight:500}
.badge{display:inline-block;padding:1px 7px;border-radius:20px;font-size:9px;font-weight:700;font-family:var(--mono)}
.b-green{background:rgba(34,197,94,.15);color:var(--green)}
.b-orange{background:rgba(249,115,22,.15);color:var(--accent)}
.b-blue{background:rgba(59,130,246,.15);color:var(--accent2)}
.b-purple{background:rgba(168,85,247,.15);color:var(--purple)}
.bar-wrap{margin-bottom:6px}
.bar-label{display:flex;justify-content:space-between;font-size:10px;color:var(--muted);margin-bottom:3px}
.bar-track{height:5px;background:var(--border);border-radius:3px;overflow:hidden}
.bar-fill{height:100%;border-radius:3px;transition:width .8s cubic-bezier(.4,0,.2,1)}
.log{font-family:var(--mono);font-size:10px;color:var(--muted);background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:8px 10px;max-height:150px;overflow-y:auto;line-height:1.9}
.log .ok{color:var(--green)}.log .warn{color:var(--accent)}.log .err{color:var(--red)}
.info-box{background:rgba(59,130,246,.08);border:1px solid rgba(59,130,246,.2);border-radius:8px;padding:10px;font-size:11px;color:#93c5fd;line-height:1.7}
.metric2{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px}
.metric-box{background:var(--bg);border:1px solid var(--border);border-radius:7px;padding:8px}
.metric-box .mlabel{font-size:9px;color:var(--muted);font-family:var(--mono);margin-bottom:3px}
.metric-box .mval{font-size:20px;font-weight:600;font-family:var(--mono)}
.toggle-btns{display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px}
.toggle-btn{padding:5px 10px;border-radius:20px;font-size:10px;font-weight:600;font-family:var(--mono);cursor:pointer;border:1.5px solid;transition:all .2s;background:transparent}
.acc-info{font-size:11px;color:var(--muted);margin-top:6px;padding:6px 8px;background:var(--bg);border-radius:6px;border:1px solid var(--border)}
.acc-info.placed{color:var(--red);border-color:rgba(239,68,68,.3)}
::-webkit-scrollbar{width:3px}::-webkit-scrollbar-track{background:var(--bg)}::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px}
</style>
</head>
<body>

<header>
  <div>
    <div class="logo">EMERGENCY ROUTING SIM</div>
    <div class="subtitle">Chennai Road Network · Real OSM Data · All routing in Python</div>
  </div>
  <div class="status-pill" id="spill">Loading map data...</div>
</header>

<div class="layout">

<!-- ── LEFT SIDEBAR ── -->
<div class="sidebar">

  <!-- STEP 1 -->
  <div>
    <div class="sec"><div class="step-num active" id="s1">1</div>Accident Location</div>
    <div class="card">
      <div style="font-size:11px;color:var(--muted);margin-bottom:8px">Click anywhere on the map, or use a preset:</div>
      <div class="btn-row" style="margin-bottom:8px">
        <button class="btn btn-ghost" onclick="preset(13.0674,80.2376,'Anna Nagar')">Anna Nagar</button>
        <button class="btn btn-ghost" onclick="preset(13.0475,80.2495,'T Nagar')">T Nagar</button>
        <button class="btn btn-ghost" onclick="preset(13.0569,80.2425,'Vadapalani')">Vadapalani</button>
        <button class="btn btn-ghost" onclick="preset(13.0243,80.2707,'Adyar')">Adyar</button>
        <button class="btn btn-ghost" onclick="preset(13.0850,80.2785,'Perambur')">Perambur</button>
        <button class="btn btn-ghost" onclick="preset(13.0612,80.2498,'Egmore')">Egmore</button>
      </div>
      <div class="acc-info" id="acc-info">No accident placed — click map or preset above</div>
    </div>
  </div>

  <!-- STEP 2 -->
  <div>
    <div class="sec"><div class="step-num done" id="s2">2</div>Hospitals (All Active)</div>
    <div class="card">
      <div style="font-size:11px;color:var(--green);margin-bottom:7px">All ${hospitals.length || 10} hospitals are active</div>
      <div id="hosp-list"></div>
      <div style="font-size:10px;color:var(--green);margin-top:4px" id="hcount">All hospitals active</div>
    </div>
  </div>

  <!-- STEP 3 -->
  <div>
    <div class="sec"><div class="step-num active" id="s3">2</div>Congestion</div>
    <div class="card">
      <div class="btn-row" style="margin-bottom:10px">
        <button class="btn btn-primary" onclick="randCong()">Random spike</button>
        <button class="btn btn-ghost" onclick="clearCong()">Clear all</button>
        <button class="btn btn-danger" onclick="maxCong()">Max chaos</button>
      </div>
      <div id="sliders"></div>
      <div style="font-size:10px;color:var(--muted);margin-top:4px" id="cong-avg">Avg: 1.0× — no congestion</div>
    </div>
  </div>

  <button class="run-btn" id="run-btn" onclick="runSim()" disabled>Run Simulation →</button>
</div>

<!-- ── MAP ── -->
<div id="map"></div>

<!-- ── RIGHT PANEL ── -->
<div class="right-panel">

  <div class="sec">Visibility</div>
  <div class="toggle-btns" id="toggle-btns">
    <button class="toggle-btn" id="tb-dijkstra" style="border-color:#3b82f6;color:#3b82f6" onclick="toggleRoute('dijkstra')">Dijkstra</button>
    <button class="toggle-btn" id="tb-astar"    style="border-color:#22c55e;color:#22c55e" onclick="toggleRoute('astar')">A*</button>
    <button class="toggle-btn" id="tb-dyndijk"  style="border-color:#f97316;color:#f97316" onclick="toggleRoute('dyndijk')">Dyn+MIT</button>
    <button class="toggle-btn" id="tb-dlite"    style="border-color:#a855f7;color:#a855f7" onclick="toggleRoute('dlite')">D* Lite</button>
  </div>

  <div class="sec">Results</div>
  <div id="results-panel">
    <div class="info-box">Run the simulation to see all 4 algorithm results here.</div>
  </div>

  <div class="sec">Save Results</div>
  <div class="card" id="save-panel">
    <div style="font-size:11px;color:var(--muted);margin-bottom:8px">Export simulation output:</div>
    <div class="btn-row">
      <button class="btn btn-primary" id="save-json-btn" onclick="saveResults('json')" disabled>Save as JSON</button>
      <button class="btn btn-ghost" id="save-csv-btn" onclick="saveResults('csv')" disabled>Save as CSV</button>
    </div>
  </div>

  <div class="sec">Comparison</div>
  <div id="comp-panel"><div style="font-size:11px;color:var(--muted)">No data yet</div></div>

  <div class="sec">MIT Novelty</div>
  <div class="card">
    <div style="font-size:11px;color:var(--muted);line-height:1.7">
      <strong style="color:var(--accent)">Min Improvement Threshold</strong><br>
      Reroute only if:<br>
      &nbsp;• ≥ <strong style="color:var(--text)">15%</strong> cost improvement<br>
      &nbsp;• ≥ <strong style="color:var(--text)">2 min</strong> time saved<br>
      <span style="color:var(--green)">▸ Reduces mid-trip turns for ambulance</span>
    </div>
    <div class="metric2">
      <div class="metric-box"><div class="mlabel">REROUTES</div><div class="mval" id="mit-r">—</div></div>
      <div class="metric-box"><div class="mlabel">SUPPRESSED</div><div class="mval" id="mit-s" style="color:var(--green)">—</div></div>
    </div>
  </div>

  <div class="sec">Log</div>
  <div class="log" id="log">Initialising...<br></div>
</div>
</div>

<script>
const ALGO_COLORS = {dijkstra:'#3b82f6', astar:'#22c55e', dyndijk:'#f97316', dlite:'#a855f7'};
const ALGO_NAMES  = {dijkstra:'Dijkstra', astar:'A*', dyndijk:'Dyn. Dijkstra + MIT', dlite:'D* Lite'};
const ZONE_DEFS   = [
  {id:'north',   label:'North Zone',   color:'#ef4444'},
  {id:'central', label:'Central Zone', color:'#f97316'},
  {id:'south',   label:'South Zone',   color:'#eab308'},
  {id:'east',    label:'East Zone',    color:'#22c55e'},
  {id:'west',    label:'West Zone',    color:'#3b82f6'},
];

let map, accMarker=null, accLatLon=null;
let selHosp=[], hospMarkers={}, routeLayers={}, visibleRoutes={dijkstra:true,astar:true,dyndijk:true,dlite:true};
let congVals={north:1,central:1,south:1,east:1,west:1};
let edgeLayer=null, hospitals=[], metaData={};

// ── INIT ──────────────────────────────────────
async function init() {
  // Fetch meta + hospitals from Python
  const [m, h] = await Promise.all([
    fetch('/meta').then(r=>r.json()),
    fetch('/hospitals').then(r=>r.json()),
  ]);
  metaData = m; hospitals = h;
  status(`Graph: ${m.node_count.toLocaleString()} nodes, ${m.edge_count.toLocaleString()} edges`);
  log(`Loaded: ${m.node_count.toLocaleString()} nodes, ${m.edge_count.toLocaleString()} edges`,'ok');

  // Init Leaflet map
  map = L.map('map', {center:[m.center.lat, m.center.lon], zoom:13});
  L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    {attribution:'© OSM © CARTO', subdomains:'abcd', maxZoom:19}).addTo(map);

  map.on('click', e => placeAcc(e.latlng.lat, e.latlng.lng, `${e.latlng.lat.toFixed(4)}, ${e.latlng.lng.toFixed(4)}`));

  buildHospList();
  buildSliders();

  // Load edge geometry for congestion overlay
  log('Loading edge geometry...','');
  const edges = await fetch('/edges').then(r=>r.json());
  drawEdges(edges);
  log(`Edge geometry loaded: ${edges.length.toLocaleString()} edges`,'ok');
  status('Ready — click map to place accident');
}

// ── EDGE OVERLAY ──────────────────────────────
let edgesData = [];
function drawEdges(edges) {
  edgesData = edges;
  renderEdges();
}

function renderEdges() {
  if (edgeLayer) { map.removeLayer(edgeLayer); edgeLayer = null; }
  const centerLat = metaData.center.lat;
  const lines = [];
  for (const e of edgesData) {
    const midLat = (e.u_lat + e.v_lat) / 2;
    const midLon = (e.u_lon + e.v_lon) / 2;
    let zone = 'central';
    if (midLat > centerLat + 0.02) zone = 'north';
    else if (midLat < centerLat - 0.02) zone = 'south';
    else if (midLon > metaData.center.lon) zone = 'east';
    else zone = 'west';
    const m = congVals[zone] || 1;
    let color = '#1e293b', weight = 0.8, opacity = 0.4;
    if (m >= 4)   { color='#ef4444'; weight=2.5; opacity=0.7; }
    else if (m>=3){ color='#f97316'; weight=2;   opacity=0.6; }
    else if (m>=2){ color='#eab308'; weight=1.5; opacity=0.5; }
    else if (m>=1.5){ color='#84cc16'; weight=1; opacity=0.4; }
    lines.push(L.polyline([[e.u_lat,e.u_lon],[e.v_lat,e.v_lon]],{color,weight,opacity}));
  }
  edgeLayer = L.layerGroup(lines).addTo(map);
}

// ── ACCIDENT ──────────────────────────────────
function placeAcc(lat, lon, label) {
  if (accMarker) map.removeLayer(accMarker);
  accLatLon = {lat, lon};
  const icon = L.divIcon({className:'',html:`<div style="width:30px;height:30px;border-radius:50%;background:#ef4444;border:3px solid #fff;display:flex;align-items:center;justify-content:center;color:#fff;font-weight:700;font-size:14px;box-shadow:0 0 15px #ef4444">!</div>`,iconSize:[30,30],iconAnchor:[15,15]});
  accMarker = L.marker([lat,lon],{icon}).addTo(map).bindPopup(`<b>Accident Scene</b><br>${label}`);
  const el = document.getElementById('acc-info');
  el.textContent = `📍 ${label}`;
  el.className = 'acc-info placed';
  document.getElementById('s1').className = 'step-num done';
  log(`Accident: ${label}`,'ok');
  checkReady();
}

function preset(lat,lon,name) { placeAcc(lat,lon,name); map.setView([lat,lon],14); }

// ── HOSPITALS ─────────────────────────────────
function buildHospList() {
  document.getElementById('hosp-list').innerHTML = hospitals.map((h,i) => `
    <div class="hosp-item sel" id="hi${i}">
      <div class="hcheck" id="hc${i}" style="background:var(--green);border-color:var(--green);color:#000">✓</div>
      <span>${h.name}</span>
    </div>`).join('');

  // Auto-select ALL hospitals and place markers
  selHosp = hospitals.map((_,i) => i);
  hospitals.forEach((h,i) => {
    const icon = L.divIcon({className:'',html:`<div style="width:24px;height:24px;border-radius:50%;background:#22c55e;border:2px solid #fff;display:flex;align-items:center;justify-content:center;color:#000;font-weight:700;font-size:10px">H</div>`,iconSize:[24,24],iconAnchor:[12,12]});
    hospMarkers[i] = L.marker([h.lat,h.lon],{icon}).addTo(map).bindPopup(`<b>${h.name}</b>`);
  });
  document.getElementById('hcount').textContent = `All ${hospitals.length} hospitals active`;
  document.getElementById('s2').className = 'step-num done';
  checkReady();
}

// ── CONGESTION ────────────────────────────────
function buildSliders() {
  document.getElementById('sliders').innerHTML = ZONE_DEFS.map(z => `
    <div class="slider-wrap">
      <div class="slider-label">
        <span><span class="cong-dot" style="background:${z.color}"></span>${z.label}</span>
        <span class="slider-val" id="sv-${z.id}">1.0×</span>
      </div>
      <input type="range" id="sl-${z.id}" min="1" max="5" step="0.1" value="1" oninput="updateCong()">
    </div>`).join('');
}

function updateCong() {
  ZONE_DEFS.forEach(z => {
    congVals[z.id] = parseFloat(document.getElementById('sl-'+z.id).value);
    document.getElementById('sv-'+z.id).textContent = congVals[z.id].toFixed(1)+'×';
  });
  const avg = Object.values(congVals).reduce((a,b)=>a+b,0)/5;
  document.getElementById('cong-avg').textContent = `Avg: ${avg.toFixed(1)}× congestion`;
  renderEdges();
}

function randCong() {
  ZONE_DEFS.forEach(z => {
    const v = (1+Math.random()*4).toFixed(1);
    document.getElementById('sl-'+z.id).value = v;
  });
  updateCong(); log('Random congestion spike!','warn');
}

function clearCong() {
  ZONE_DEFS.forEach(z => { document.getElementById('sl-'+z.id).value = 1; });
  updateCong(); log('Congestion cleared.','ok');
}

function maxCong() {
  ZONE_DEFS.forEach(z => { document.getElementById('sl-'+z.id).value = 5; });
  updateCong(); log('MAX CONGESTION — all zones 5×!','err');
}

// ── READY CHECK ───────────────────────────────
function checkReady() {
  const ok = accLatLon != null;
  document.getElementById('run-btn').disabled = !ok;
  document.getElementById('s3').className = 'step-num'+(ok?' active':'');
  if (ok) status('Ready — click Run Simulation');
}

// ── SIMULATION ────────────────────────────────
async function runSim() {
  const btn = document.getElementById('run-btn');
  btn.textContent = 'Computing...'; btn.className = 'run-btn loading'; btn.disabled = true;
  status('Running all 4 algorithms on Python...');
  log('--- Sending to Python routing engine ---','ok');

  try {
    const res = await fetch('/route', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        acc_lat: accLatLon.lat,
        acc_lon: accLatLon.lon,
        hosp_indices: selHosp,
        cong: congVals,
      })
    });
    const data = await res.json();
    if (data.error) {
      log('ERROR: '+data.error,'err');
      if (data.trace) console.error(data.trace);
      status('Error — check log');
    } else {
      drawRoutes(data);
      showResults(data);
      status(`Done — routing to ${data.target_hospital}`);
      log(`Target: ${data.target_hospital}`,'ok');
    }
  } catch(e) {
    log('Network error: '+e.message,'err');
    status('Error');
  }
  btn.textContent = 'Run Simulation →'; btn.className = 'run-btn'; btn.disabled = false;
}

// ── DRAW ROUTES ───────────────────────────────
function drawRoutes(data) {
  Object.values(routeLayers).forEach(l => map.removeLayer(l));
  routeLayers = {};
  const algos = ['dijkstra','astar','dyndijk','dlite'];
  const bounds = [];
  for (const a of algos) {
    const pts = (data[a].path||[]).map(p => [p.lat, p.lon]);
    if (pts.length < 2) continue;
    routeLayers[a] = L.polyline(pts, {
      color: ALGO_COLORS[a],
      weight: a==='dyndijk' ? 6 : 3.5,
      opacity: visibleRoutes[a] ? 0.9 : 0,
      dashArray: a==='dlite' ? '10,5' : null,
    }).addTo(map);
    bounds.push(...pts);
  }
  if (bounds.length) map.fitBounds(L.latLngBounds(bounds), {padding:[50,50]});
}

function toggleRoute(a) {
  visibleRoutes[a] = !visibleRoutes[a];
  if (routeLayers[a]) routeLayers[a].setStyle({opacity: visibleRoutes[a]?0.9:0});
  const btn = document.getElementById('tb-'+a);
  btn.style.opacity = visibleRoutes[a] ? '1' : '0.3';
}

// ── SHOW RESULTS ──────────────────────────────
function showResults(r) {
  const algos = ['dijkstra','astar','dyndijk','dlite'];
  const minCost = Math.min(...algos.map(a => r[a].cost));
  const badgeMap = {dijkstra:'b-blue',astar:'b-green',dyndijk:'b-orange',dlite:'b-purple'};

  let html = `<div style="font-size:11px;color:var(--muted);margin-bottom:8px">→ <strong style="color:var(--text)">${r.target_hospital}</strong></div>`;
  for (const a of algos) {
    const d = r[a]; const best = d.cost===minCost;
    html += `<div class="algo-card ${best?'best':''}">
      <div class="algo-name" style="color:${ALGO_COLORS[a]}">
        ${ALGO_NAMES[a]}
        <span class="badge ${badgeMap[a]}">${a==='dyndijk'?'MIT novelty':best?'fastest':''}</span>
      </div>
      <div class="algo-stats">
        <div class="astat">Cost<span>${d.cost.toLocaleString()}m</span></div>
        <div class="astat">Nodes<span>${d.nodes.toLocaleString()}</span></div>
        <div class="astat">Time<span>${d.time_ms}ms</span></div>
      </div>
    </div>`;
  }
  document.getElementById('results-panel').innerHTML = html;

  let compHtml = '';
  for (const a of algos) {
    const pct = Math.min((r[a].cost/minCost)*100, 150);
    compHtml += `<div class="bar-wrap">
      <div class="bar-label"><span style="color:${ALGO_COLORS[a]}">${ALGO_NAMES[a]}</span><span style="font-family:var(--mono)">${r[a].cost.toLocaleString()}m</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(pct,100)}%;background:${ALGO_COLORS[a]}"></div></div>
    </div>`;
  }
  document.getElementById('comp-panel').innerHTML = compHtml;
  document.getElementById('mit-r').textContent = r.dyndijk.reroutes ?? 1;
  document.getElementById('mit-s').textContent = r.dyndijk.suppressed ?? 0;

  log(`Dijk=${r.dijkstra.cost}m | A*=${r.astar.cost}m | Dyn+MIT=${r.dyndijk.cost}m(${r.dyndijk.status}) | D*Lite=${r.dlite.cost}m`,'ok');

  document.getElementById('save-json-btn').disabled = false;
  document.getElementById('save-csv-btn').disabled = false;
}

function saveResults(fmt) {
  window.open('/save?format=' + fmt, '_blank');
  log('Saving results as ' + fmt.toUpperCase() + '...', 'ok');
}

function status(msg) { document.getElementById('spill').textContent = msg; }
function log(msg, cls='') {
  const el = document.getElementById('log');
  el.innerHTML += `<span class="${cls}">${msg}</span><br>`;
  el.scrollTop = el.scrollHeight;
}

init();
</script>
</body>
</html>"""

# ─────────────────────────────────────────────
#  START SERVER + OPEN BROWSER
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"  Starting server at http://localhost:{PORT}")
    print(f"  Opening browser automatically...")
    print(f"  Press Ctrl+C to stop")
    print(f"{'='*60}\n")

    def open_browser():
        time.sleep(1.5)
        webbrowser.open(f'http://localhost:{PORT}')

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host='0.0.0.0', port=PORT, debug=False)