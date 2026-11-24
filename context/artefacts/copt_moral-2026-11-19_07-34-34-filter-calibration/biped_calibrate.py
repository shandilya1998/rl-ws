"""Evaluate candidate ActuatorAdequacyFilter settings for the biped against the three copt_moral runs.
A setting must pass every design of the two link length runs. It is scored by the share of the actuator run's
random phase it refuses and by the mean within generation fitness z of the CMA-ES designs it refuses and keeps."""
import pandas as pd, numpy as np, itertools
S = pd.read_csv('biped_static.csv'); C = pd.read_csv('biped_cmaes_fitness_static.csv'); A = pd.read_csv('biped_static_all_run.csv')
LL = S[S.run != '2026-11-19_07-34-34'].copy(); Ar = A[A.generation < 15].copy()
VL = {'ODrive-D5065-DD': 200, 'TMotor-AK80-6': 89.5, 'MAB-MD80': 89.5, 'ANYdrive-3': 12, 'TMotor-AK80-9': 59.7, 'Bota-Roboticer-50': 15,
      'Unitree-A1': 21, 'TMotor-AK10-9': 33.5, 'MIT-Cheetah-3': 25, 'HEBI-X8-16': 1.57, 'Unitree-B1': 18, 'TRON1-ABAD': 23,
      'TRON1-HIP': 20, 'TRON1-KNEE': 14, 'TRON1-ANKLE': 20}
DONOR = {'abad': 'TRON1-ABAD', 'hip': 'TRON1-HIP', 'knee': 'TRON1-KNEE', 'ankle': 'TRON1-ANKLE'}
for g in DONOR: LL[f'{g}_actuator'] = DONOR[g]
def refused(d, k, load, sag, vmin):
    r = np.zeros(len(d), bool)
    for c, t in load.items(): r |= (k * d[f'actuator_peak_load_{c}'] > t).values
    for c, t in sag.items(): r |= (d[f'actuator_sag_rad_{c}'] > t).values
    for c, t in vmin.items(): r |= (d[f'{c}_actuator'].map(VL) < t).values
    return r
def report(name, k, load, sag, vmin):
    rl, ra, rc = refused(LL, k, load, sag, vmin), refused(Ar, k, load, sag, vmin), refused(C, k, load, sag, vmin)
    print(f'{name:34s} LL refused {rl.sum():4d}/{len(LL)} | ALL random refused {ra.mean():.3f} | CMA refused n={rc.sum():4d} z={C.fit_z[rc].mean():+.2f}, kept z={C.fit_z[~rc].mean():+.2f}')
K = 2.0
V = {'abad': 10.0, 'hip': 10.0, 'knee': 12.0, 'ankle': 20.0}
report('velocity only', K, {}, {}, V)
report('knee load 0.60', K, {'knee': 0.60}, {}, {})
report('abad, hip load 0.10', K, {'abad': 0.10, 'hip': 0.10}, {}, {})
report('knee sag 0.34', K, {}, {'knee': 0.34}, {})
report('velocity + knee 0.60', K, {'knee': 0.60}, {}, V)
report('recommended', K, {'abad': 0.10, 'hip': 0.10, 'knee': 0.60}, {'knee': 0.34}, V)
report('recommended, knee v 14', K, {'abad': 0.10, 'hip': 0.10, 'knee': 0.60}, {'knee': 0.34}, {**V, 'knee': 14.0})
report('recommended, abad hip 0.06', K, {'abad': 0.06, 'hip': 0.06, 'knee': 0.60}, {'knee': 0.34}, V)
report('recommended, knee 0.50', K, {'abad': 0.10, 'hip': 0.10, 'knee': 0.50}, {'knee': 0.34}, V)
report('recommended, knee 0.70', K, {'abad': 0.10, 'hip': 0.10, 'knee': 0.70}, {'knee': 0.34}, V)
print('\nper pick refusal share in the CMA-ES phase under the recommended setting')
rc = refused(C, K, {'abad': 0.10, 'hip': 0.10, 'knee': 0.60}, {'knee': 0.34}, V); C['ref'] = rc
for g in ('abad', 'hip', 'knee', 'ankle'):
    t = C.groupby(f'{g}_actuator').agg(n=('ref', 'size'), refused=('ref', 'mean'), fit_z=('fit_z', 'mean'))
    print(g, t.sort_values('fit_z').round(2).T.to_string(), sep='\n')
