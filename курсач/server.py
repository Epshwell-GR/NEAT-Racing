import json
import os
import copy
import pickle
import glob
import re
import neat
from itertools import count
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pathlib import Path

app = FastAPI()
BASE = Path(__file__).parent

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return HTMLResponse(content=(BASE / "index.html").read_text(encoding="utf-8"),
                       headers={"Cache-Control": "no-store, no-cache, must-revalidate",
                                "Pragma": "no-cache", "Expires": "0"})

with open(BASE / "track.json", "r", encoding="utf-8") as f:
    _tracks_data = json.load(f)

TRACKS = _tracks_data["tracks"]
CKPT_DIR = BASE / "checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

TRACK_NAME = ""
SPAWN = None
WALLS = []
CHECKPOINTS = []
CP_RADIUS = 55
SX = SY = SA = 0

def apply_track(idx):
    global TRACK_NAME, SPAWN, WALLS, CHECKPOINTS, CP_RADIUS, SX, SY, SA
    t = TRACKS[idx % len(TRACKS)]
    TRACK_NAME = t["name"]
    SPAWN = t["spawn"]
    WALLS = []
    for seg in ["outer", "inner"]:
        pts = t["walls"][seg]
        for i in range(len(pts) - 1):
            WALLS.append({"x1": pts[i][0], "y1": pts[i][1],
                          "x2": pts[i+1][0], "y2": pts[i+1][1]})
    CHECKPOINTS = [tuple(c) for c in t["checkpoints"]]
    CP_RADIUS = t.get("cp_radius", 55)
    SX, SY = SPAWN["x"], SPAWN["y"]
    SA = SPAWN["angle"]

apply_track(0)

def track_preview(t):
    """Компактное описание трассы для мини-схем в интерфейсе."""
    walls = []
    for seg in ["outer", "inner"]:
        pts = t["walls"][seg]
        for i in range(len(pts) - 1):
            walls.append([pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1]])
    return {"id": t["id"], "name": t["name"], "walls": walls,
            "spawn": t["spawn"], "checkpoints": t["checkpoints"],
            "cp_radius": t.get("cp_radius", 55)}


TRACK_PREVIEWS = [track_preview(t) for t in TRACKS]

config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                     neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     str(BASE / "config-feedforward.txt"))


CP_PER_LAP = 8  # число чекпоинтов на круг (для подсчёта кругов в фитнесе)


def calc_fitness(max_dist, checkpoints, next_cp_dist):
    """Фитнес машинки: путь + чекпоинты + круги + бонус за близость к следующему чекпоинту."""
    bonus = max(0.0, 100.0 - next_cp_dist)
    laps = checkpoints // CP_PER_LAP
    return max_dist + checkpoints * 200.0 + laps * 1000.0 + bonus


def latest_checkpoint(track_id):
    prefix = f"neat-checkpoint-{track_id}-"
    files = glob.glob(str(CKPT_DIR / (prefix + "*")))
    nums = []
    for f in files:
        m = re.search(r"neat-checkpoint-" + re.escape(track_id) + r"-(\d+)$", os.path.basename(f))
        if m:
            nums.append((int(m.group(1)), f))
    if not nums:
        return None
    nums.sort()
    return nums[-1][1]


class EVO:
    def __init__(self):
        global config
        self.track_idx = 0
        self.best_per_track = {}
        apply_track(0)
        lf = latest_checkpoint(TRACKS[0]["id"])
        if lf:
            self.pop = neat.Checkpointer.restore_checkpoint(lf)
            config = self.pop.config
            self.generation = self.pop.generation
            if self.pop.population:
                bk = max(self.pop.population, key=lambda k: self.pop.population[k].fitness)
                self.best_ever = self.pop.population[bk].fitness
                self.best_genome = copy.deepcopy(self.pop.population[bk])
            else:
                self.best_ever = 0.0
                self.best_genome = None
            best_file = CKPT_DIR / f"neat-best-{TRACKS[self.track_idx]['id']}.pkl"
            if best_file.exists():
                try:
                    with open(best_file, "rb") as f:
                        data = pickle.load(f)
                    if data.get("best_ever", 0) > self.best_ever:
                        self.best_ever = data["best_ever"]
                        self.best_genome = copy.deepcopy(data.get("best_genome"))
                except Exception as e:
                    print("best load failed:", e)
            print("Loaded checkpoint gen", self.generation)
        else:
            self.pop = neat.Population(config)
            self.generation = 0
            self.best_ever = 0.0
            self.best_genome = None
            print("New run")
        self.pop.add_reporter(neat.StdOutReporter(True))
        self.genomes = {}
        self.nets = {}
        self.champ = 0
        self.rebuild()
        tid = TRACKS[self.track_idx]["id"]
        self.best_per_track[tid] = (self.best_ever,
                                    copy.deepcopy(self.best_genome) if self.best_genome else None)

    def rebuild(self):
        self.genomes = {}
        self.nets = {}
        for k, g in self.pop.population.items():
            g.fitness = 0.0
            self.genomes[k] = g
            self.nets[k] = neat.nn.FeedForwardNetwork.create(g, config)

    def step(self):
        global config
        bk = max(self.genomes, key=lambda k: self.genomes[k].fitness)
        bg = self.genomes[bk]
        bf = bg.fitness
        improved = (self.best_genome is None) or (bf > self.best_ever)
        if improved:
            self.best_ever = bf
            self.best_genome = copy.deepcopy(bg)
            try:
                tid = TRACKS[self.track_idx]["id"]
                prefix = str(CKPT_DIR / f"neat-checkpoint-{tid}-")
                cp = neat.Checkpointer(1, None, prefix)
                cp.save_checkpoint(config, self.pop.population, self.pop.species, self.generation)
                new_file = str(CKPT_DIR / (f"neat-checkpoint-{tid}-" + str(self.generation)))
                for f in glob.glob(str(CKPT_DIR / (f"neat-checkpoint-{tid}-" + "*"))):
                    if os.path.abspath(f) != os.path.abspath(new_file):
                        try:
                            os.remove(f)
                        except OSError:
                            pass
                print("RECORD", round(bf, 1), "saved")
                try:
                    tid = TRACKS[self.track_idx]["id"]
                    with open(CKPT_DIR / f"neat-best-{tid}.pkl", "wb") as f:
                        pickle.dump({"best_ever": self.best_ever, "best_genome": self.best_genome}, f)
                except Exception as e:
                    print("best save failed:", e)
            except Exception as e:
                print("checkpoint save failed:", e)
        if improved:
            # speciate + reproduce (standard NEAT)
            self.pop.species.speciate(config, self.pop.population, self.generation)
            newpop = self.pop.reproduction.reproduce(config, self.pop.species, config.pop_size, self.generation)
            if not newpop:
                print("Extinction - restarting population")
                self.pop = neat.Population(config)
                self.pop.species.speciate(config, self.pop.population, self.generation)
                newpop = self.pop.population
            # Absolute elitism: keep the best-ever genome unmutated in the new population
            if self.best_genome is not None and newpop:
                elite = copy.deepcopy(self.best_genome)
                elite.fitness = 0.0
                new_key = max(newpop.keys()) + 1
                elite.key = new_key
                if len(newpop) >= config.pop_size:
                    del newpop[max(newpop.keys())]
                newpop[new_key] = elite
                self.pop.reproduction.genome_indexer = count(new_key + 1)
        else:
            print("No improvement (", round(bf, 1), "<=", round(self.best_ever, 1),
                  ") - reverting population to best genome")
            newpop = {}
            for i in range(config.pop_size):
                key = next(self.pop.reproduction.genome_indexer)
                c = copy.deepcopy(self.best_genome)
                c.key = key
                c.fitness = 0.0
                if i > 0:
                    c.mutate(config.genome_config)
                newpop[key] = c
            # rebuild species set for the reverted population
            self.pop.species = config.species_set_type(config.species_set_config, self.pop.reporters)
            self.pop.species.speciate(config, newpop, self.generation)
        self.pop.population = newpop
        self.generation += 1
        self.champ = bk
        self.rebuild()
        print("Generation", self.generation)

    def switch_track(self, idx):
        global config
        # save current progress for current track
        self._save_checkpoint_current()
        self.track_idx = idx % len(TRACKS)
        apply_track(self.track_idx)
        tid = TRACKS[self.track_idx]["id"]
        # restore best from memory if available
        if tid in self.best_per_track:
            be, bg = self.best_per_track[tid]
            self.best_ever = be
            self.best_genome = copy.deepcopy(bg) if bg is not None else None
        else:
            self.best_ever = 0.0
            self.best_genome = None
        lf = latest_checkpoint(tid)
        if lf:
            self.pop = neat.Checkpointer.restore_checkpoint(lf)
            config = self.pop.config
            self.generation = self.pop.generation
            if self.pop.population:
                bk = max(self.pop.population, key=lambda k: self.pop.population[k].fitness)
                ckpt_best = self.pop.population[bk].fitness
                if self.best_genome is None or ckpt_best > self.best_ever:
                    self.best_ever = ckpt_best
                    self.best_genome = copy.deepcopy(self.pop.population[bk])
            best_file = CKPT_DIR / f"neat-best-{tid}.pkl"
            if best_file.exists():
                try:
                    with open(best_file, "rb") as f:
                        data = pickle.load(f)
                    if data.get("best_ever", 0) > self.best_ever:
                        self.best_ever = data["best_ever"]
                        self.best_genome = copy.deepcopy(data.get("best_genome"))
                except Exception as e:
                    print("best load failed:", e)
            self.pop.add_reporter(neat.StdOutReporter(True))
        else:
            self.pop = neat.Population(config)
            self.generation = 0
            self.pop.add_reporter(neat.StdOutReporter(True))
        self.genomes = {}
        self.nets = {}
        self.champ = 0
        self.rebuild()
        self.best_per_track[tid] = (self.best_ever,
                                    copy.deepcopy(self.best_genome) if self.best_genome else None)
        print("Switched to track", tid, "gen", self.generation)

    def _save_checkpoint_current(self):
        tid = TRACKS[self.track_idx]["id"]
        self.best_per_track[tid] = (self.best_ever,
                                    copy.deepcopy(self.best_genome) if self.best_genome else None)
        # persist best-ever separately
        try:
            with open(CKPT_DIR / f"neat-best-{tid}.pkl", "wb") as f:
                pickle.dump({"best_ever": self.best_ever, "best_genome": self.best_genome}, f)
        except Exception as e:
            print("best save failed:", e)
        if self.best_genome is None:
            return
        try:
            prefix = str(CKPT_DIR / f"neat-checkpoint-{tid}-")
            cp = neat.Checkpointer(1, None, prefix)
            cp.save_checkpoint(config, self.pop.population, self.pop.species, self.generation)
            new_file = str(CKPT_DIR / (f"neat-checkpoint-{tid}-" + str(self.generation)))
            for f in glob.glob(str(CKPT_DIR / (f"neat-checkpoint-{tid}-" + "*"))):
                if os.path.abspath(f) != os.path.abspath(new_file):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            print("Saved checkpoint for track", tid, "gen", self.generation)
        except Exception as e:
            print("checkpoint save failed:", e)

_evo = None


def get_evo():
    """Ленивое создание эволюции: при импорте модуля обучение не запускается."""
    global _evo
    if _evo is None:
        _evo = EVO()
    return _evo


def parse_ws_message(raw):
    """Разбирает сообщение клиента. Возвращает (msg, error)."""
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError:
        return None, "invalid json"
    if not isinstance(msg, dict):
        return None, "message must be a json object"
    if "cars" in msg and not isinstance(msg["cars"], list):
        return None, "cars must be a list"
    return msg, None


@app.websocket("/ws/evolution")
async def ws_ep(ws: WebSocket):
    evo = get_evo()
    await ws.accept()
    print("Client connected")
    ids = list(evo.genomes.keys())
    await ws.send_text(json.dumps({
        "t": "init", "pop_size": len(ids), "car_ids": ids,
        "tracks": TRACK_PREVIEWS,
        "track_id": TRACKS[evo.track_idx]["id"],
        "track_name": TRACK_NAME,
        "checkpoints": CHECKPOINTS, "cp_radius": CP_RADIUS, "walls": WALLS,
        "gen": evo.generation, "best": evo.best_ever, "champion_id": evo.champ,
        "start_x": SX, "start_y": SY, "start_angle": SA}))
    active = True
    try:
        while True:
            raw = await ws.receive_text()
            msg, err = parse_ws_message(raw)
            if err:
                await ws.send_text(json.dumps({"t": "error", "message": err}))
                continue
            if msg.get("t") == "select_track":
                tid = msg.get("track_id")
                idx = next((i for i, t in enumerate(TRACKS) if t["id"] == tid), None)
                if idx is None:
                    await ws.send_text(json.dumps(
                        {"t": "error", "message": "unknown track"}))
                    continue
                evo.switch_track(idx)
                ids = list(evo.genomes.keys())
                await ws.send_text(json.dumps({
                    "t": "reset", "gen": evo.generation, "best": evo.best_ever,
                    "pop_size": len(ids), "car_ids": ids, "champion_id": evo.champ,
                    "track_id": TRACKS[evo.track_idx]["id"],
                    "track_name": TRACK_NAME,
                    "checkpoints": CHECKPOINTS, "cp_radius": CP_RADIUS, "walls": WALLS,
                    "start_x": SX, "start_y": SY, "start_angle": SA}))
                continue
            cars = msg.get("cars", [])
            if not active:
                continue
            if (len(cars) > 0 and isinstance(cars[0], list)
                    and len(cars[0]) == 4):
                print("=== Gen", evo.generation, "ended ===")
                for c in cars:
                    if not isinstance(c, list) or len(c) < 4:
                        continue
                    try:
                        cid = c[0]
                        md = float(c[1] or 0)
                        mc = int(c[2] or 0)
                        dn = float(c[3] or 999)
                    except (TypeError, ValueError):
                        continue
                    if cid in evo.genomes:
                        fit = calc_fitness(md, mc, dn)
                        evo.genomes[cid].fitness = fit
                        print("  ID", cid, "dist", round(md), "cp", mc, "fit", round(fit, 1))
                active = False
                evo.step()
                ids = list(evo.genomes.keys())
                await ws.send_text(json.dumps({
                    "t": "reset", "gen": evo.generation, "best": evo.best_ever,
                    "pop_size": len(ids), "car_ids": ids, "champion_id": evo.champ,
                    "track_id": TRACKS[evo.track_idx]["id"],
                    "track_name": TRACK_NAME,
                    "checkpoints": CHECKPOINTS, "cp_radius": CP_RADIUS, "walls": WALLS,
                    "start_x": SX, "start_y": SY, "start_angle": SA}))
                active = True
                continue
            actions = []
            for c in cars:
                if not isinstance(c, list) or len(c) < 7:
                    continue
                try:
                    cid = c[0]
                    sensors = [float(v) for v in c[1:6]]
                    speed = float(c[6])
                except (TypeError, ValueError):
                    continue
                if cid not in evo.genomes:
                    continue
                out = evo.nets[cid].activate(sensors + [speed])
                actions.append([cid, out[0], out[1]])
            await ws.send_text(json.dumps({"t": "action", "cars": actions}))
    except WebSocketDisconnect:
        print("Client disconnected")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
