#!/usr/bin/env python3
"""Substitute {{keys}} in manuscript.tex.in from figures/data/*.json -> manuscript.tex. Fails on unresolved keys."""
import os, re, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); D = os.path.join(ROOT, 'figures', 'data')
J = lambda *p: json.load(open(os.path.join(*p)))
res = J(D, 'results.json'); sens = J(D, 'sensitivity.json'); r2 = J(D, 'run2.json'); ep = J(D, 'exact_perm.json')
pg = J(ROOT, 'data', 'odra_prediction.json'); pa1 = J(ROOT, 'data', 'aachen_prediction.json'); pa2 = J(ROOT, 'data', 'aachen_prediction2.json'); ck = J(ROOT, 'data', 'odra_v5_ckpt.json')
ids2 = J(ROOT, 'data2', 'job_ids.json'); ids1 = {'0': 'db0n4994b8bs73aae8f0', '1': 'db0n4gta9i7c7398qrp0'}
f2 = lambda x: '%.2f' % x; f3 = lambda x: '%.3f' % x; pc = lambda x: '%.0f' % (100 * x); pc1 = lambda x: '%.1f' % (100 * x)
v5t, v5c, v5s = res['odra_v5/target:dt=0.5'], res['odra_v5/control:dt=0.5'], res['odra_v5/target:dt=0.15']
v4t = res['odra_v4/target:onereset']; a = {k: res['aachen/' + k] for k in ('T05', 'C05', 'T015', 'T030')}
pk = pg['konfiguracje']; fault = sens['fault_patches']
K = {}
K['odra_t05_P'] = f2(v5t['P_want']); K['odra_t05_P_pct'] = pc(v5t['P_want']); K['odra_c05_P'] = f2(v5c['P_want']); K['odra_c05_P_pct'] = pc(v5c['P_want'])
K['odra_t015_P3c'] = f2(v5s['P_want']); K['odra_t015_P3c_pct'] = pc(v5s['P_want']); K['odra_t015_Ptr_pct'] = pc(v5s['types']['transposition'])
K['odra_nboot'] = str(v5t['n_boot']); K['odra_perm_n'] = str(ep['target:dt=0.5']['perms'].get('(1, 2, 0)', 0))
K['odra_null_3c_pct'] = pc(ck['_analysis']['target:dt=0.5']['null_shuffled_theta']['3-cycle'])
K['odra_pred_t05'] = f2(pk['target:dt=0.5']['bootstrap']['3-cycle']); K['odra_pred_c05'] = f2(pk['control:dt=0.5']['bootstrap']['identity'])
K['odra_pred_t015'] = f2(pk['target:dt=0.15']['bootstrap']['3-cycle']); K['odra_pred_t015_pct'] = pc(pk['target:dt=0.15']['bootstrap']['3-cycle'])
K['odra_pred_t015_tr_pct'] = pc(pk['target:dt=0.15']['bootstrap']['transposition']); ci = pk['target:dt=0.15']['ci95']; K['odra_pred_t015_ci'] = '%.2f, %.2f' % tuple(ci)
K['odra_pred_t015_ci_pct'] = '%s--%s' % (pc(ci[0]), pc(ci[1]))
K['odra_cz'] = '32'; K['ach_cz'] = '31'; K['odra_t5'] = '4.7'; K['odra_pred_scale'] = '0.34'
K['odra_scale_t'] = f2(v5t['scale']); K['odra_scale_t_pct'] = pc(v5t['scale']); K['odra_v4_scale'] = f2(v4t['scale']); K['odra_v4_P3c_pct'] = pc(v4t['P_want'])
K['odra_resid_t05'] = '%.1f' % v5t['resid_rel']; K['odra_resid_t015'] = '%.1f' % v5s['resid_rel']
# Aachen run 1
K['ach_shots'] = '300'; K['ach_boot_n'] = '3000'
sg = a['T05']['singles']; K['ach_t05_singles'] = ', '.join(f2(s['P']) for s in sg[:-1]) + ' and ' + f2(sg[-1]['P'])
K['ach_t05_n_total'] = str(a['T05']['replicas'] + r2['T05']['n_all']); K['ach_t05_pool_pct'] = pc(sens['T05']['boot_all']['3-cycle']); K['ach_t05_all'] = f3(sens['T05']['boot_all']['3-cycle'])
c = sens['C05']; K['ach_c05_all'] = f3(c['boot_all']['identity']); K['ach_c05_all_pct'] = pc(c['boot_all']['identity']); K['ach_c05_good'] = f3(c['boot_good']['identity']); K['ach_c05_good_pct'] = pc(c['boot_good']['identity'])
K['ach_c05_n'] = str(len(a['C05']['singles'])); K['ach_c05_ident_n'] = str(sum(s['type'] == 'identity' for s in a['C05']['singles']))
K['ach_fault1'] = f2(sens['anc4_marginal'][str(fault[0])]); K['ach_fault2'] = f2(sens['anc4_marginal'][str(fault[1])])
K['ach_t015_all'] = f2(sens['T015']['boot_all']['3-cycle']); K['ach_t015_P3c_pct'] = pc(sens['T015']['boot_all']['3-cycle']); K['ach_t015_type'] = max(sens['T015']['boot_all'], key=sens['T015']['boot_all'].get)
K['ach_t030_all'] = f2(sens['T030']['boot_all']['3-cycle']); K['ach_t030_P3c_pct'] = pc(sens['T030']['boot_all']['3-cycle'])
for key, nm in (('t05', 'T05'), ('c05', 'C05'), ('t015', 'T015'), ('t030', 'T030')):
    K[f'ach_pred_{key}_single'] = f2(pa1[nm]['P_single_patch_point_correct']); K[f'ach_pred_{key}_pool'] = f2(pa1[nm]['P_pooled_correct_and_boot_ge_095'])
for key, nm in (('t05', 'T05'), ('c05', 'C05'), ('t015', 'T015')):
    K[f'ach2_pred_{key}_single'] = f2(pa2[nm]['P_single_patch_point_correct']); K[f'ach2_pred_{key}_pool'] = f2(pa2[nm]['P_pooled_correct_and_boot_ge_095'])
K['ach2_pred_c05_mean'] = f2(pa2['C05']['mean_boot_pooled'])
K['ach_job0'] = ids1['0']; K['ach_job1'] = ids1['1']; K['ach2_job0'] = ids2['0']; K['ach2_job1'] = ids2['1']
# run 2
K['ach2_shots'] = '180'
t5 = [x for x in r2['run2'] if x['cfg'] == 'T05']; K['ach2_t05_singles'] = ' and '.join(f2(x['P']) for x in t5)
K['ach2_t05_pct'] = pc1(r2['T05']['run2_all']['3-cycle']); K['ach2_t05_all'] = f3(r2['T05']['run2_all']['3-cycle'])
K['ach2_c05_pct'] = pc(r2['C05']['run2_all']['identity']); K['ach2_c05_all'] = f3(r2['C05']['run2_all']['identity'])
K['ach2_c05_ident_n'] = str(sum(x['top'] == 'identity' for x in r2['run2'] if x['cfg'] == 'C05'))
deg = max((x for x in r2['run2'] if x['cfg'] == 'C05'), key=lambda x: x['anc4']); K['ach2_deg_anc'] = f2(deg['anc4']); K['ach2_deg_scale'] = f2(deg['scale'])
K['ach_comb_n'] = str(r2['C05']['n1_all'] + r2['C05']['n_all']); K['ach_comb_all_pct'] = pc1(r2['C05']['comb_all']['identity']); K['ach_comb_good_pct'] = pc1(r2['C05']['comb_good']['identity'])
K['ach2_t015_all'] = f2(r2['T015']['run2_all'].get('3-cycle', 0)); K['ach2_t015_P3c_pct'] = pc(r2['T015']['run2_all'].get('3-cycle', 0))
s = open(os.path.join(ROOT, 'manuscript.tex.in')).read()
miss = sorted(set(re.findall(r'\{\{([A-Za-z0-9_]+)\}\}', s)) - set(K))
assert not miss, f'unresolved keys: {miss}'
for k, v in K.items(): s = s.replace('{{' + k + '}}', v)
open(os.path.join(ROOT, 'manuscript.tex'), 'w').write(s); json.dump(K, open(os.path.join(D, 'text_numbers.json'), 'w'), indent=1); print('rendered', len(K), 'keys')
