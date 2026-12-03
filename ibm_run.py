"""Optionally submit measured QPY circuits after a local preview. No credentials are saved."""
import argparse,os,json
from pathlib import Path
from qiskit import qpy
from qiskit.primitives import StatevectorSampler

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('circuits',type=Path); cli.add_argument('destination',type=Path)
    cli.add_argument('--submit',action='store_true');cli.add_argument('--shots',type=int,default=2048)
    a=cli.parse_args()
    if a.shots<=0: raise ValueError('Set positive shots')
    with a.circuits.open('rb') as f: circuits=qpy.load(f)
    if a.destination.exists(): raise FileExistsError(a.destination)
    print(f'{len(circuits)} circuits x {a.shots} shots per circuit')
    info={'shots_per_circuit':a.shots,'source':str(a.circuits)}
    if a.submit:
        from qiskit_ibm_runtime import QiskitRuntimeService,SamplerV2
        from qiskit.transpiler import generate_preset_pass_manager
        backend=QiskitRuntimeService(channel='ibm_quantum_platform',
            token=os.environ['QISKIT_IBM_TOKEN'],instance=os.environ['QISKIT_IBM_INSTANCE']).backend(os.environ['IBM_BACKEND'])
        pm=generate_preset_pass_manager(backend=backend,optimization_level=1,seed_transpiler=11)
        bound=pm.run(circuits)
        info.update(mode='IBM QPU',device=backend.name,depths=[q.depth() for q in bound],
             two_qubit_depths=[q.depth(filter_function=lambda v:len(v.qubits)==2) for q in bound],
             physical_qubits=[q.layout.final_index_layout() for q in bound])
        job=SamplerV2(mode=backend).run(bound,shots=a.shots)
        info['job_id']=job.job_id()
        a.destination.write_text(json.dumps(info,indent=2,default=str))
        print('IBM job ID',info['job_id'],flush=True)
    else:
        info.update(mode='local simulator')
        job=StatevectorSampler(seed=11).run(circuits,shots=a.shots)
    result=job.result()
    info['counts']=[v.data.meas.get_counts() for v in result]
    if a.submit:
        try: info['usage']=job.usage()
        except Exception: pass
        try: info['metrics']=job.metrics()
        except Exception: pass
    a.destination.write_text(json.dumps(info,indent=2,default=str))
if __name__=='__main__': main()
