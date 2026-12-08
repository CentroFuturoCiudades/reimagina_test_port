// osm2streets (npm osm2streets-js, wasm) for ingestion/street_geometry.py.
//
//   node run.mjs <dir of osm2streets-js> [native]  < network.osm  > out.json
//
// Reads OSM XML on stdin and writes {"plain": GeoJSON, "lanes": GeoJSON} on stdout:
// ``plain`` has a polygon per road (``osm_way_ids``, ``src_i``, ``dst_i``) and per
// intersection (``id``, ``osm_node_ids``); ``lanes`` one per lane. osm2streets' log
// goes to stderr.
//
// With ``native``, {"plain", "roads", "intersections"}: no lane polygons, but per
// road its lanes left to right (``lt``, ``dir``, ``width`` in metres), its OSM ways
// and its reference and centre lines (the centre line trimmed at its junctions) in
// osm2streets' own metres (street_geometry fits them to the input's), and per
// intersection its ``kind``. osm2lanes is off: the lanes are osm2streets' own (3 m
// driving lanes, 1.5 m sidewalks) and ``sidewalk`` says where they go.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

// osm2streets prints its log on the console: keep stdout for the answer.
for (const level of ["log", "info", "debug", "warn"]) console[level] = console.error;
const pkg = process.argv[2];
const m = await import(pathToFileURL(join(pkg, "osm2streets_js.js")).href);
m.initSync(readFileSync(join(pkg, "osm2streets_js_bg.wasm")));
const input = {
  debug_each_step: false,
  dual_carriageway_experiment: false,
  sidepath_zipping_experiment: false,
  inferred_sidewalks: true,
  inferred_kerbs: true,
  date_time: null,
  override_driving_side: "",
  // Read sidewalk:left/right:width (0.1.4 ignores them otherwise).
  osm2lanes: process.argv[3] !== "native",
};
const net = new m.JsStreetNetwork(readFileSync(0, "utf8"), "", input);
if (process.argv[3] === "native") {
  const full = JSON.parse(net.toJson());
  const pts = (line) => line.pts.map((p) => [p.x / 1e4, p.y / 1e4]);
  const roads = Object.values(full.roads).map(([, r]) => ({
    id: r.id,
    osm_ids: r.osm_ids,
    src_i: r.src_i,
    dst_i: r.dst_i,
    lanes: r.lane_specs_ltr.map((l) => ({
      lt: typeof l.lt === "string" ? l.lt : Object.keys(l.lt)[0],
      dir: l.dir,
      width: l.width / 1e4,
    })),
    reference: pts(r.reference_line),
    center: pts(r.center_line),
  }));
  const intersections = Object.values(full.intersections).map(([, i]) => ({
    id: i.id,
    kind: i.kind,
  }));
  process.stdout.write(
    JSON.stringify({ plain: JSON.parse(net.toGeojsonPlain()), roads, intersections }),
  );
} else {
  process.stdout.write(
    `{"plain":${net.toGeojsonPlain()},"lanes":${net.toLanePolygonsGeojson()}}`,
  );
}
