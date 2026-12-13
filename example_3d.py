"""Build an orbitable skeleton comparison from the bundled Hopper recordings."""
from pathlib import Path
import gymnasium
from policydiff import Run, save
from policydiff.adapters import skeleton
from policydiff.cli import read

model = Path(gymnasium.__file__).parent/'envs/mujoco/assets/hopper.xml'
episode = read(None)[0]
runs = []
for recorded in episode['runs']:
    run = Run(recorded['name'])
    for row in recorded['frames']:
        run.log(dict(zip(['X (m)','Height (m)','Pitch (rad)','Hip (rad)','Knee (rad)','Ankle (rad)'],row[:6])),
                dict(zip(['Hip','Knee','Ankle'],row[12:15])),row[-1])
    runs.append(skeleton(run,model,[row[:6] for row in recorded['frames']]))
save('skeleton.json', *runs, dt=episode['dt'], seed=episode['seed'], task='Hopper 3D',
     outcomes=[r['outcome'] for r in episode['runs']])
