# setup.py — запусти: python setup.py
import os

# === SERVER.PY ===
server = []
server.append('import json, os, copy, neat')
server.append('from fastapi import FastAPI, WebSocket, WebSocketDisconnect')
server.append('from fastapi.responses import HTMLResponse')
server.append('from pathlib import Path')
server.append('app = FastAPI()')
server.append('BASE = Path(__file__).parent')
server.append('@app.get("/", response_class=HTMLResponse)')
server.append('async def get_index():')
server.append('    return HTMLResponse(content=(BASE / "index.html").read_text(encoding="utf-8"))')
server.append('with open(BASE / "track.json", "r", encoding="utf-8") as f:')
server.append('    track = json.load(f)')
server.append('SPAWN = track["spawn"]')
server.append('WALLS = []')
server.append('for seg in ["outer", "inner"]:')
server.append('    pts = track["walls"][seg]')
server.append('    for i in range(len(pts) - 1):')
server.append('        WALLS.append({"x1": pts[i][0], "y1": pts[i][1], "x2": pts[i+1][0], "y2": pts[i+1][1]})')
server.append('CHECKPOINTS = [(150,300),(150,450),(400,450),(650,450),(650,300),(650,150),(400,150),(200,150)]')
server.append('CP_RADIUS = 55')
server.append('CKPT_FILE = "neat-checkpoint"')
server.append('SX, SY, SA = SPAWN["x"], SPAWN["y"], SPAWN["angle"]')
server.append('config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, "config-feedforward.txt")')
server.append('class EVO:')
server.append('    def __init__(self):')
server.append('        if os.path.exists(CKPT_FILE):')
server.append('            cp = neat.Checkpointer.restore_checkpoint(CKPT_FILE)')
server.append('            self.pop = cp.population')
server.append('            self.generation = cp.generation')
server.append('            self.best_ever = cp.best_fitness')
server.append('            self.best_genome = copy.copy(cp.population[cp.best_genome_key])')
server.append('            print("Loaded gen", self.generation)')
server.append('        else:')
server.append('            self.pop = neat.Population(config)')
server.append('            self.generation = 0')
server.append('            self.best_ever = 0.0')
server.append('            self.best_genome = None')
server.append('            print("New run")')
server.append('        self.pop.add_reporter(neat.StdOutReporter(True))')
server.append('        self.genomes = {}')
server.append('        self.nets = {}')
server.append('        self.champ = 0')
server.append('        self.rebuild()')
server.append('    def rebuild(self):')
server.append('        self.genomes = {}')
server.append('        self.nets = {}')
server.append('        for i, (k, g) in enumerate(self.pop.population.items()):')
server.append('            g.key = i')
server.append('            g.fitness = 0.0')
server.append('            self.genomes[i] = g')
server.append('            self.nets[i] = neat.nn.FeedForwardNetwork.create(g, config)')
server.append('    def step(self):')
server.append('        bk = max(self.genomes, key=lambda k: self.genomes[k].fitness)')
server.append('        bg = self.genomes[bk]')
server.append('        bf = bg.fitness')
server.append('        if self.best_genome is None or bf > self.best_ever:')
server.append('            self.best_ever = bf')
server.append('            self.best_genome = copy.copy(bg)')
server.append('            neat.Checkpointer(self.generation, self.pop, bf).save_checkpoint(CKPT_FILE)')
server.append('            print("RECORD", round(bf,1), "saved")')
server.append('        src = self.best_genome')
server.append('        n = self.pop.config.pop_size')
server.append('        newpop = {}')
server.append('        for i in range(n):')
server.append('            c = copy.copy(src)')
server.append('            c.key = i')
server.append('            c.fitness = 0.0')
server.append('            if i > 0: c.mutate(config)')
server.append('            newpop[i] = c')
server.append('        self.pop.population = newpop')
server.append('        self.pop.species.speciate(config, newpop, self.generation)')
server.append('        self.generation += 1')
server.append('        self.champ = 0')
server.append('        self.rebuild()')
server.append('        print("Generation", self.generation)')
server.append('evo = EVO()')
server.append('@app.websocket("/ws/evolution")')
server.append('async def ws_ep(ws: WebSocket):')
server.append('    await ws.accept()')
server.append('    print("Client connected")')
server.append('    ids = list(evo.genomes.keys())')
server.append('    await ws.send_text(json.dumps({"t":"init","pop_size":len(ids),"car_ids":ids,"checkpoints":CHECKPOINTS,"cp_radius":CP_RADIUS,"walls":WALLS,"gen":evo.generation,"best":evo.best_ever,"champion_id":evo.champ,"start_x":SX,"start_y":SY,"start_angle":SA}))')
server.append('    active = True')
server.append('    try:')
server.append('        while True:')
server.append('            raw = await ws.receive_text()')
server.append('            cars = json.loads(raw).get("cars", [])')
server.append('            if not active: continue')
server.append('            if len(cars) > 0 and len(cars[0]) == 4:')
server.append('                print("=== Gen", evo.generation, "ended ===")')
server.append('                for c in cars:')
server.append('                    cid, md, mc, dn = c[0], float(c[1] or 0), int(c[2] or 0), float(c[3] or 999)')
server.append('                    if cid in evo.genomes:')
server.append('                        fit = md + mc*200.0 + max(0, 100 - dn)')
server.append('                        evo.genomes[cid].fitness = fit')
server.append('                        print("  ID", cid, "dist", round(md), "cp", mc, "fit", round(fit,1))')
server.append('                active = False')
server.append('                evo.step()')
server.append('                ids = list(evo.genomes.keys())')
server.append('                await ws.send_text(json.dumps({"t":"reset","gen":evo.generation,"best":evo.best_ever,"pop_size":len(ids),"car_ids":ids,"champion_id":evo.champ}))')
server.append('                continue')
server.append('            actions = []')
server.append('            for c in cars:')
server.append('                cid, sensors, speed = c[0], c[1:6], c[6]')
server.append('                if cid not in evo.genomes: continue')
server.append('                out = evo.nets[cid].activate(list(sensors)+[speed])')
server.append('                actions.append([cid, out[0], out[1]])')
server.append('            await ws.send_text(json.dumps({"t":"action","cars":actions}))')
server.append('    except WebSocketDisconnect:')
server.append('        print("Client disconnected")')
server.append('if __name__ == "__main__":')
server.append('    import uvicorn')
server.append('    uvicorn.run(app, host="0.0.0.0", port=8000)')

# === INDEX.HTML ===
html = []
html.append('<!DOCTYPE html><html><head><meta charset="UTF-8"><title>NEAT Racing</title>')
html.append('<style>body{margin:0;background:#1a1a1a;color:#fff;font-family:sans-serif;display:flex;flex-direction:column;align-items:center}')
html.append('canvas{background:#0d0d0d;border:2px solid #444;margin-top:10px}')
html.append('#ui{margin:10px;font-size:14px;display:flex;gap:10px;flex-wrap:wrap;justify-content:center}')
html.append('.stat{background:#333;padding:4px 8px;border-radius:4px}.champ{background:#5a4a00;border:1px solid #ffdd00}')
html.append('</style></head><body>')
html.append('<div id="ui"><div class="stat">Gen:<span id="gen">0</span></div>')
html.append('<div class="stat">Alive:<span id="alive">0</span></div>')
html.append('<div class="stat">Best:<span id="best">0</span></div>')
html.append('<div class="stat">CP:<span id="lcp">0</span>/8</div>')
html.append('<div class="stat">Dist:<span id="ldist">0</span>px</div>')
html.append('<div class="stat champ">ID<span id="cid">0</span></div></div>')
html.append('<canvas id="c" width="800" height="600"></canvas>')
html.append('<script>')
html.append("const cv=document.getElementById('c'),cx=cv.getContext('2d');")
html.append("const genEl=document.getElementById('gen'),alEl=document.getElementById('alive');")
html.append("const bsEl=document.getElementById('best'),lcpEl=document.getElementById('lcp');")
html.append("const ldEl=document.getElementById('ldist'),cidEl=document.getElementById('cid');")
html.append("let IDS=[],CH=0,SX=150,SY=150,SA=1.57,WALLS=[],CP=[],CPR=55;")
html.append("const RAY=200,IDLE_T=8000,IDLE_D=15;")
html.append("function li(x1,y1,x2,y2,x3,y3,x4,y4){let d=(x1-x2)*(y3-y4)-(y1-y2)*(x3-x4);if(d===0)return null;let t=((x1-x3)*(y3-y4)-(y1-y3)*(x3-x4))/d;let u=-((x1-x2)*(y1-y3)-(y1-y2)*(x1-x3))/d;if(t>=0&&t<=1&&u>=0&&u<=1)return t*Math.hypot(x2-x1,y2-y1);return null;}")
html.append("class Car{constructor(id){this.id=id;this.x=SX;this.y=SY;this.a=SA;this.v=0;this.alive=true;this.s=[0,0,0,0,0];this.sa=[-Math.PI/2,-Math.PI/4,0,Math.PI/4,Math.PI/2];this.ncp=1;this.passed=0;this.t0=performance.now();this.dist=0;this.lx=this.x;this.ly=this.y;this.idle=false;this.maxD=0;this.maxC=0;}")
html.append("upd(th,st){if(!this.alive)return;this.v+=th*0.3;this.v*=0.96;this.v=Math.max(0,Math.min(6,this.v));this.a+=st*0.06*(this.v/6);this.x+=Math.cos(this.a)*this.v;this.y+=Math.sin(this.a)*this.v;this.dist+=Math.hypot(this.x-this.lx,this.y-this.ly);this.lx=this.x;this.ly=this.y;const c=CP[this.ncp];if(c&&Math.hypot(this.x-c[0],this.y-c[1])<CPR){this.passed++;this.ncp=(this.ncp+1)%CP.length;}for(let i=0;i<5;i++){let a=this.a+this.sa[i];let rx=this.x+Math.cos(a)*RAY,ry=this.y+Math.sin(a)*RAY,m=RAY;for(const w of WALLS){const h=li(this.x,this.y,rx,ry,w.x1,w.y1,w.x2,w.y2);if(h!==null&&h<m)m=h;}this.s[i]=m/RAY;}if(this.s.some(v=>v<0.03))this.alive=false;if(performance.now()-this.t0>IDLE_T&&this.dist<IDLE_D){this.alive=false;this.idle=true;}const cd=Math.hypot(this.x-SX,this.y-SY);if(cd>this.maxD)this.maxD=cd;if(this.passed>this.maxC)this.maxC=this.passed;}")
html.append("draw(isC,isL){if(!this.alive)return;cx.save();cx.translate(this.x,this.y);cx.rotate(this.a);cx.fillStyle=isC?'#ffdd00':(isL?'#ff8800':'#ff4444');cx.fillRect(-10,-5,20,10);cx.restore();cx.fillStyle='#fff';cx.font='10px sans-serif';cx.textAlign='left';cx.fillText('CP'+this.ncp,this.x-12,this.y+18);cx.strokeStyle='rgba(0,255,0,0.35)';cx.lineWidth=1;for(let i=0;i<5;i++){let a=this.a+this.sa[i],l=this.s[i]*RAY;cx.beginPath();cx.moveTo(this.x,this.y);cx.lineTo(this.x+Math.cos(a)*l,this.y+Math.sin(a)*l);cx.stroke();}}}")
html.append("let cars=[],acts={},ws,started=false,ended=false;")
html.append("function conn(){ws=new WebSocket('ws://localhost:8000/ws/evolution');ws.onopen=()=>{console.log('connected');started=false;ended=false;};ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.t==='init'||d.t==='reset'){if(d.t==='init'){CP=d.checkpoints;CPR=d.cp_radius;WALLS=d.walls;SX=d.start_x;SY=d.start_y;SA=d.start_angle;}genEl.innerText=d.gen;bsEl.innerText=(d.best||0).toFixed(1);IDS=d.car_ids;CH=d.champion_id;cidEl.innerText=CH;ended=false;reset();started=true;console.log('Gen',d.gen,'cars',IDS.length);}else if(d.t==='action'){d.cars.forEach(a=>acts[a[0]]={t:a[1],s:a[2]});}};ws.onclose=()=>{started=false;setTimeout(conn,1000);};}")
html.append("function reset(){cars=[];acts={};for(const id of IDS)cars.push(new Car(id));}")
html.append("function loop(){if(!started){requestAnimationFrame(loop);return;}const alive=cars.filter(c=>c.alive);alEl.innerText=alive.length;let lead=alive.reduce((b,c)=>Math.hypot(c.x-SX,c.y-SY)>Math.hypot(b.x-SX,b.y-SY)?c:b,alive[0]||{x:SX,y:SY,passed:0});lcpEl.innerText=lead.passed||0;ldEl.innerText=Math.hypot(lead.x-SX,lead.y-SY).toFixed(0);if(alive.length===0&&!ended){ended=true;const fin=cars.map(c=>{const cp=CP[c.ncp];return [c.id,c.maxD,c.maxC,cp?Math.hypot(c.x-cp[0],c.y-cp[1]):999];});if(ws.readyState===1)ws.send(JSON.stringify({cars:fin}));}else if(alive.length>0){const st=alive.map(c=>[c.id,...c.s,c.v,c.ncp,c.x,c.y]);if(ws.readyState===1)ws.send(JSON.stringify({cars:st}));}cars.forEach(c=>{if(c.alive&&acts[c.id])c.upd(acts[c.id].t,acts[c.id].s);});cx.clearRect(0,0,800,600);cx.fillStyle='rgba(255,255,255,0.3)';cx.beginPath();cx.arc(SX,SY,12,0,Math.PI*2);cx.fill();cx.fillStyle='#fff';cx.font='11px sans-serif';cx.textAlign='center';cx.fillText('START',SX,SY+22);cx.strokeStyle='#888';cx.lineWidth=4;WALLS.forEach(w=>{cx.beginPath();cx.moveTo(w.x1,w.y1);cx.lineTo(w.x2,w.y2);cx.stroke();});CP.forEach((p,i)=>{cx.beginPath();cx.arc(p[0],p[1],CPR,0,Math.PI*2);if(lead&&lead.ncp===i){cx.fillStyle='rgba(255,221,0,0.3)';cx.strokeStyle='#ffdd00';}else{cx.fillStyle='rgba(0,200,100,0.15)';cx.strokeStyle='#00c864';}cx.fill();cx.lineWidth=2;cx.stroke();cx.fillStyle='#fff';cx.font='bold 14px sans-serif';cx.textAlign='center';cx.fillText(i,p[0],p[1]+5);});cars.filter(c=>!c.alive).forEach(c=>{cx.strokeStyle='#555';cx.lineWidth=2;cx.beginPath();cx.moveTo(c.x-8,c.y-8);cx.lineTo(c.x+8,c.y+8);cx.moveTo(c.x+8,c.y-8);cx.lineTo(c.x-8,c.y+8);cx.stroke();});cars.filter(c=>c.alive).forEach(c=>c.draw(c.id===CH,c===lead));requestAnimationFrame(loop);}")
html.append("conn();loop();")
html.append('</script></body></html>')

# === TRACK.JSON ===
track = '{"track_id":"test_loop","spawn":{"x":150,"y":150,"angle":1.57},"walls":{"outer":[[100,100],[700,100],[700,500],[100,500],[100,100]],"inner":[[200,200],[600,200],[600,400],[200,400],[200,200]]}}'

# === CONFIG ===
cfg = """[NEAT]
fitness_criterion     = max
fitness_threshold     = 10000
pop_size              = 10
reset_on_extinction   = True
no_fitness_termination = False

[DefaultGenome]
num_inputs              = 6
num_hidden              = 0
num_outputs             = 2
feed_forward            = True
compatibility_disjoint_coefficient = 1.0
compatibility_weight_coefficient   = 0.5
conn_add_prob           = 0.5
conn_delete_prob        = 0.5
node_add_prob           = 0.2
node_delete_prob        = 0.2
activation_default      = tanh
activation_mutate_rate  = 0.1
activation_options      = tanh
aggregation_default     = sum
aggregation_mutate_rate = 0.0
aggregation_options     = sum
bias_init_mean          = 0.0
bias_init_stdev         = 1.0
bias_max_value          = 30.0
bias_min_value          = -30.0
bias_mutate_power       = 0.5
bias_mutate_rate        = 0.7
bias_replace_rate       = 0.1
enabled_default         = True
enabled_mutate_rate     = 0.01
response_init_mean      = 1.0
response_init_stdev     = 0.0
response_max_value      = 30.0
response_min_value      = -30.0
response_mutate_power   = 0.0
response_mutate_rate    = 0.0
response_replace_rate   = 0.0
weight_init_mean        = 0.0
weight_init_stdev       = 1.0
weight_max_value        = 30
weight_min_value        = -30
weight_mutate_power     = 0.5
weight_mutate_rate      = 0.8
weight_replace_rate     = 0.1

[DefaultSpeciesSet]
compatibility_threshold = 3.0

[DefaultStagnation]
species_fitness_func = max
max_stagnation       = 15
species_elitism      = 2

[DefaultReproduction]
elitism            = 2
survival_threshold = 0.2
"""

# Запись файлов
with open('server.py', 'w', encoding='utf-8') as f:
    f.write('\n'.join(server))
print("server.py created")

with open('index.html', 'w', encoding='utf-8') as f:
    f.write('\n'.join(html))
print("index.html created")

with open('track.json', 'w', encoding='utf-8') as f:
    f.write(track)
print("track.json created")

with open('config-feedforward.txt', 'w', encoding='utf-8') as f:
    f.write(cfg)
print("config-feedforward.txt created")

print("\nDone! Now run: python server.py")