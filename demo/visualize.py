import json
import math
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "graph"

REGION_COLORS = {
    "AU": "#f0a500",  # Amber
    "MY": "#00b4a6",  # Teal
    "UK": "#9f7aea",  # Purple
    "IN": "#f97316",  # Coral
    "GLOBAL": "#888888",
}

def load_fixtures(fixture_dir: Path = FIXTURE_DIR) -> list[dict[str, Any]]:
    """Read all *.json from fixture_dir. Returns list of raw fixture dicts."""
    fixtures = []
    if fixture_dir.exists():
        for path in sorted(fixture_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                fixtures.extend(data)
            else:
                fixtures.append(data)
    return fixtures

def to_vis_network_data(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns {"nodes": [...], "edges": [...]} JSON-serializable dict
    for the vis-network interactive canvas.
    """
    nodes_map: dict[str, dict[str, Any]] = {}
    edges_list: list[dict[str, Any]] = []

    for fix in fixtures:
        meta = fix.get("metadata", {})
        doc_id = meta.get("source_document_id", fix.get("id", "unknown"))
        region = meta.get("region", "GLOBAL")
        color = REGION_COLORS.get(region, REGION_COLORS["GLOBAL"])

        # Document node
        if doc_id not in nodes_map:
            nodes_map[doc_id] = {
                "id": doc_id,
                "label": f"Doc: {doc_id}",
                "group": "document",
                "color": {"background": "#333", "border": color},
                "font": {"color": "#fff"},
                "shape": "box",
                "properties": {
                    "type": "Document",
                    "region": region,
                    "source": doc_id,
                    "lifecycle_stage": meta.get('lifecycle_stage'),
                    "page": f"{meta.get('page_range', [None])[0]}" if meta.get('page_range') else None,
                    "blurb": fix.get("contextual_blurb")
                }
            }

        entities = fix.get("expected_entities", [])
        for ent in entities:
            ent_id = f"{region}_{ent}"
            if ent_id not in nodes_map:
                nodes_map[ent_id] = {
                    "id": ent_id,
                    "label": ent,
                    "group": "entity",
                    "color": {"background": color, "border": "#fff"},
                    "font": {"color": "#fff"},
                    "shape": "dot",
                    "size": 15,
                    "properties": {
                        "type": "Entity",
                        "region": region,
                        "source": doc_id,
                        "lifecycle_stage": meta.get('lifecycle_stage'),
                        "page": f"{meta.get('page_range', [None])[0]}" if meta.get('page_range') else None,
                        "blurb": fix.get("contextual_blurb")
                    }
                }
            
            # Connect Document to Entity (simulating graph structure)
            edges_list.append({
                "from": doc_id,
                "to": ent_id,
                "color": {"color": "#666", "highlight": "#58a6ff"},
                "arrows": {"to": {"enabled": True, "scaleFactor": 1.2}},
                "title": "Contains/Mentions",
                "label": "MentionedIn",
                "font": {"size": 11, "strokeWidth": 3, "strokeColor": "#161b22", "color": "#ccc"},
                "properties": {
                    "source": doc_id,
                    "page": f"{meta.get('page_range', [None])[0]}" if meta.get('page_range') else None
                }
            })
            
        # Add edges between entities if there are multiple
        edge_types = fix.get("expected_edges", [])
        if len(entities) >= 2 and edge_types:
            for i in range(len(entities) - 1):
                e_type = edge_types[min(i, len(edge_types)-1)]
                from_id = f"{region}_{entities[i]}"
                to_id = f"{region}_{entities[i+1]}"
                edges_list.append({
                    "from": from_id,
                    "to": to_id,
                    "label": e_type,
                    "color": {"color": color, "highlight": "#58a6ff"},
                    "arrows": {"to": {"enabled": True, "scaleFactor": 1.2}},
                    "font": {"size": 11, "strokeWidth": 3, "strokeColor": "#161b22", "color": "#ccc"},
                    "properties": {
                        "source": doc_id,
                        "page": f"{meta.get('page_range', [None])[0]}" if meta.get('page_range') else None
                    }
                })

    return {
        "nodes": list(nodes_map.values()),
        "edges": edges_list,
        "fixtures": fixtures
    }

def db_graph_to_vis_network_data(node_records: list[Any], edge_records: list[Any]) -> dict[str, Any]:
    """
    Transforms raw FalkorDB / Graphiti query records into vis-network node/edge format.
    """
    nodes_map: dict[str, dict[str, Any]] = {}
    edges_list: list[dict[str, Any]] = []

    for row in node_records:
        n = row.get("n") if isinstance(row, dict) else row
        if not n:
            continue
        props = getattr(n, "properties", {}) if hasattr(n, "properties") else (n if isinstance(n, dict) else {})
        labels = getattr(n, "labels", []) if hasattr(n, "labels") else props.get("labels", [])
        
        node_id = props.get("uuid") or props.get("name") or str(getattr(n, "id", "node"))
        name = props.get("name") or node_id
        region = props.get("group_id") or props.get("region") or "GLOBAL"
        color = REGION_COLORS.get(region, REGION_COLORS["GLOBAL"])
        
        node_type = labels[0] if labels else props.get("type", "Entity")
        is_doc = "Document" in labels or node_type == "Document"
        summary = props.get("summary") or props.get("blurb") or props.get("description") or ""

        nodes_map[node_id] = {
            "id": node_id,
            "label": name,
            "group": "document" if is_doc else "entity",
            "color": {"background": "#333" if is_doc else color, "border": color if is_doc else "#fff"},
            "font": {"color": "#fff"},
            "shape": "box" if is_doc else "dot",
            "size": 15 if not is_doc else 25,
            "properties": {
                "type": node_type,
                "region": region,
                "source": props.get("source_doc") or props.get("source") or name,
                "lifecycle_stage": props.get("lifecycle_stage") or props.get("gl_agl_stage") or "FINAL",
                "blurb": summary,
            }
        }

    for row in edge_records:
        r = row.get("r") if isinstance(row, dict) else None
        a = row.get("a") if isinstance(row, dict) else None
        b = row.get("b") if isinstance(row, dict) else None
        
        if not r:
            continue
            
        r_props = getattr(r, "properties", {}) if hasattr(r, "properties") else (r if isinstance(r, dict) else {})
        rel_type = getattr(r, "relation", None) or getattr(r, "type", None) or r_props.get("name") or "RELATES_TO"
        
        source_id = r_props.get("source_node_uuid") or r_props.get("source_uuid")
        if not source_id and a:
            a_props = getattr(a, "properties", {}) if hasattr(a, "properties") else {}
            source_id = a_props.get("uuid") or a_props.get("name")
            
        target_id = r_props.get("target_node_uuid") or r_props.get("target_uuid")
        if not target_id and b:
            b_props = getattr(b, "properties", {}) if hasattr(b, "properties") else {}
            target_id = b_props.get("uuid") or b_props.get("name")
            
        if source_id and target_id and source_id in nodes_map and target_id in nodes_map:
            fact = r_props.get("fact") or ""
            region = r_props.get("group_id") or "GLOBAL"
            color = REGION_COLORS.get(region, REGION_COLORS["GLOBAL"])
            
            edges_list.append({
                "from": source_id,
                "to": target_id,
                "label": rel_type,
                "title": fact or rel_type,
                "color": {"color": color, "highlight": "#58a6ff"},
                "arrows": {"to": {"enabled": True, "scaleFactor": 1.2}},
                "font": {"size": 11, "strokeWidth": 3, "strokeColor": "#161b22", "color": "#ccc"},
                "properties": {
                    "fact": fact,
                    "region": region,
                    "source": r_props.get("source_doc") or r_props.get("source") or ""
                }
            })

    return {
        "nodes": list(nodes_map.values()),
        "edges": edges_list
    }


def render_graph_html(fixtures: list[dict[str, Any]]) -> str:
    """
    Returns a self-contained HTML string: <div> nodes + <svg> edges.
    No external JS dependency (simulating layout).
    """
    data = to_vis_network_data(fixtures)
    nodes = data["nodes"]
    edges = data["edges"]
    
    html = ['<div style="position: relative; width: 100%; height: 400px; background: #0d1117; border: 1px solid #333; overflow: hidden; font-family: sans-serif;">']
    html.append('<svg width="100%" height="100%" style="position: absolute; top: 0; left: 0;">')
    
    random.seed(42)  # Consistent layout
    
    # Simple random circular layout
    center_x, center_y = 400, 200
    radius = 150
    node_positions = {}
    
    for i, node in enumerate(nodes):
        angle = (i / max(1, len(nodes))) * 2 * math.pi
        x = center_x + radius * math.cos(angle)
        y = center_y + radius * math.sin(angle)
        
        # Jitter
        x += random.randint(-30, 30)
        y += random.randint(-30, 30)
        
        node_positions[node["id"]] = {"x": x, "y": y}
        
    for edge in edges:
        p1 = node_positions.get(edge["from"])
        p2 = node_positions.get(edge["to"])
        if p1 and p2:
            color = edge.get("color", {}).get("color", "#666")
            html.append(f'<line x1="{p1["x"]}" y1="{p1["y"]}" x2="{p2["x"]}" y2="{p2["y"]}" stroke="{color}" stroke-width="2" />')
            
            if "label" in edge:
                mx, my = (p1["x"]+p2["x"])/2, (p1["y"]+p2["y"])/2
                html.append(f'<text x="{mx}" y="{my}" fill="#aaa" font-size="10" text-anchor="middle">{edge["label"]}</text>')
                
    html.append('</svg>')
    
    for node in nodes:
        pos = node_positions[node["id"]]
        bg = node.get("color", {}).get("background", "#333")
        border = node.get("color", {}).get("border", "#fff")
        label = node.get("label", "")
        
        if node.get("shape") == "box":
            html.append(f'<div style="position: absolute; left: {pos["x"]-50}px; top: {pos["y"]-15}px; width: 100px; height: 30px; background: {bg}; border: 2px solid {border}; color: #fff; text-align: center; line-height: 30px; border-radius: 4px; font-size: 12px; cursor: pointer;">{label}</div>')
        else:
            html.append(f'<div style="position: absolute; left: {pos["x"]-15}px; top: {pos["y"]-15}px; width: 30px; height: 30px; background: {bg}; border: 2px solid {border}; color: transparent; text-align: center; border-radius: 50%; cursor: pointer;"><span style="position: absolute; top: 35px; left: -20px; width: 70px; color: #fff; font-size: 11px;">{label}</span></div>')
            
    html.append('</div>')
    return "\n".join(html)
