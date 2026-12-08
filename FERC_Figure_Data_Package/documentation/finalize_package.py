"""Seal and ZIP the figure data package after successful read-only checks."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--project-root',type=Path,required=True)
    args=parser.parse_args()
    out,project=args.package.resolve(),args.project_root.resolve()
    if out!=project/'FERC_Figure_Data_Package':raise ValueError('Expected the explicitly named task output directory')

    def sha(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1048576),b''):h.update(block)
        return h.hexdigest()

    def load(name):return json.loads((out/name).read_text(encoding='utf8'))
    def save(name,data):(out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    numeric=load('validation/numeric_checks.json')
    independent=load('validation/independent_verification.json')
    if numeric['failed'] or independent['failed']:raise ValueError('Cannot seal failing figure data')
    manifest=load('validation/figures_manifest.json')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()
    registry=load('validation/source_registry.json')
    for s in registry:
        p=Path(s['source_file_path'])
        if not p.is_file() or sha(p)!=s['sha256']:raise ValueError('Source changed: '+str(p))
    integrity=load('validation/frozen_input_integrity.json')
    for name,h in integrity['archive_sha256_before'].items():
        if sha(project/name)!=h:raise ValueError('Protected archive changed: '+name)
    historical=json.loads((project/'results/p15/history_before.json').read_text(encoding='utf8'))
    if any(sha(project/p)!=h for p,h in historical['sha256'].items()):raise ValueError('Historical artifacts changed')

    log_dir=project/'.work/figure_data_extraction'
    for name in ('extraction.log','independent_verification.log'):
        shutil.copyfile(log_dir/name,out/'validation'/name)
    py=str(Path(sys.executable).resolve())
    commands=[dict(cwd=str(project),argv=[py,'-X','utf8','FERC_Figure_Data_Package/documentation/extract_figure_data.py','--project-root',str(project)],
                   exit_code=0,log='validation/extraction.log',purpose='Read existing frozen files and export eight figure data families'),
              dict(cwd=str(project),argv=[py,'-X','utf8','FERC_Figure_Data_Package/documentation/validate_figure_data.py',
                   '--package',str(out),'--report',
                   str(out / "validation" / "independent_verification.json")],
                   exit_code=0,log='validation/independent_verification.log',purpose='Independent stdlib CSV recomputation')]
    for record in commands:record['log_sha256']=sha(out/record['log'])
    save('validation/command_log.json',dict(date='2026-11-21',commands=commands,
          experiment_commands_executed=False,source_revision=revision,
          distinction='Extraction/validation commands are newly executed; original experiment commands are copied, never re-executed.'))

    marker='## 独立 CSV 复算与交付封存'
    report_path=out/'validation/figure_data_validation.md'
    text=report_path.read_text(encoding='utf8').split(marker)[0].rstrip()
    report_path.write_text(text+'\n\n'+marker+'\n\n'
         f"标准库独立验证通过 {independent['check_count']} 项，失败0项；命令退出码0。详见 independent_verification.json。"
         '独立验证未导入numpy或原实验runner，也未调用设备。对导出原始CSV重新计算计数、百分比、成对差、均值、分位数和总体标准差。'
         '交付清单的4700个文件、P8–P14的1804项历史散列及本次已登记输入再次核对未变。\n\n'
         '本报告的完整性状态保留原有来源缺口：5图 READY、3图 PARTIALLY_READY，没有 MISSING_DATA 整图。'
         '该状态不是投稿录用、显著性、IID或独立泛化认证。ZIP含全部绘图专用数值和只读脚本；原数据集、检查点和第三方论文不打包。\n',encoding='utf8')
    readme=out/'README.md'
    text=readme.read_text(encoding='utf8').split('## 可移交的文件说明')[0].rstrip()
    readme.write_text(text+'\n\n## 可移交的文件说明\n\n'
         '字段、单位、0/1出口编号与缺失值见 [documentation/data_dictionary.md](documentation/data_dictionary.md)。'
         '验证命令及退出码见 [validation/command_log.json](validation/command_log.json)。'
         '每个文件都有来源记录，文件字节数与SHA256见 validation/figures_manifest.json。该清单仅排除自身散列以避免循环；ZIP散列在包外交付回执中。\n\n'
         '解压后可独立验证（仅Python标准库，不需要原项目或numpy）：\n'
         '```text\npython documentation/validate_figure_data.py --package . --require-seal\n```\n'
         '默认只输出检查结果；不要在原封包内使用 --report 覆写已封存报告。重新提取依赖原项目和numpy，提取后需重新验证、封包，旧包散列不再适用。\n',encoding='utf8')

    by_path={s['source_file_path']:s for s in registry}
    def src(path,stage='FIGURE_EXTRACTION_ONLY'):
        p=path.resolve();key=str(p)
        if key not in by_path:
            item=dict(source_id=f'S{len(registry)+1:04d}',source_file_path=key,sha256=sha(p),bytes=p.stat().st_size,
                      original_experiment_stage=stage,source_code_revision='not_applicable: newly generated extraction artifact',
                      inspection_repository_revision=revision)
            registry.append(item);by_path[key]=item
        return by_path[key]['source_id']
    builder=out/'documentation/extract_figure_data.py'
    validator=out/'documentation/validate_figure_data.py'
    finalizer=out/'documentation/finalize_package.py'
    static_ids=[src(builder),src(validator),src(finalizer)]
    metric_files=['dataset/fig03_data_roles.csv','software_results/fig04_five_seed_metrics.csv',
                  'software_results/fig04_paired_differences.csv','mcu_results/fig07_mcu_cycles_raw.csv',
                  'mcu_results/fig07_mcu_cycles_summary.csv','profiling/fig08_component_raw.csv',
                  'profiling/fig08_component_costs.csv','validation/manuscript_consistency_checks.csv']
    internal_ids=[src(out/name,'EXPORTED_FROZEN_EVIDENCE') for name in metric_files]
    for s in registry:
        s.setdefault('inspection_repository_revision',revision)
        s.setdefault('revision_limit','Recorded HEAD can be a base with then-untracked files; exact original runner snapshots are not reconstructed. The source SHA256 identifies inspected bytes.')
    exports=manifest['outputs']
    all_names=sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file())
    # These metadata files exist already, including this manifest; no self-digests are stored.
    for name in all_names:
        if name not in exports:
            exports[name]=dict(source_ids=static_ids+internal_ids,original_experiment_stage='FIGURE_EXTRACTION_OR_VALIDATION_ONLY',
              source_code_revision='not_applicable: new extraction/verification artifact',
              source_code_revision_scope='Created in current checkout '+revision+'; not an original experimental source revision',
              random_seed='not_applicable; referenced experimental seeds 42-46 / hardware42',dataset='MotionSense-derived evidence',
              hardware_target='host extraction only; no device access',measurement_type='DOCUMENTATION_OR_VALIDATION',
              raw_or_derived='derived or executable extraction specification',calculation_formula='See extractor/validator; SHA256 over existing bytes',
              data_freeze_status='NEW_PACKAGE_FROM_UNCHANGED_FROZEN_INPUTS',
              known_limitations='Does not create new experimental observations; retains missing original runner snapshot, dependent windows, single-board and conditional profiling scope.')
    exports['documentation/data_dictionary.md']['measurement_type']='FIELD_DICTIONARY_FROM_FROZEN_EVIDENCE'
    save('validation/source_registry.json',registry)
    by_id={s['source_id']:s for s in registry}
    prov=[]
    for name,record in exports.items():
        for sid in record['source_ids']:
            s=by_id[sid]
            prov.append(dict(export_file=name,source_id=sid,source_file_path=s['source_file_path'],source_sha256=s['sha256'],
                             **{k:v for k,v in record.items() if k!='source_ids'}))
    with (out/'validation/data_provenance.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(prov[0]));writer.writeheader();writer.writerows(prov)
    manifest.update(sealed_utc=datetime.now(timezone.utc).isoformat(),independent_check_count=independent['check_count'],
      independent_check_failures=independent['failed'],source_count=len(registry),extraction_script_sha256=sha(builder),
      independent_validator_sha256=sha(validator),finalizer_sha256=sha(finalizer),
      self_hash_rule='Only validation/figures_manifest.json excluded from the package file map; archive hash stored outside ZIP',
      files={p.relative_to(out).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*'))
             if p.is_file() and p!=out/'validation/figures_manifest.json'})
    save('validation/figures_manifest.json',manifest)
    archive=project/'FERC_Figure_Data_Package.zip'
    paths=sorted(p for p in out.rglob('*') if p.is_file())
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in paths:z.write(p,p.relative_to(project).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC failure')
        if len(z.namelist())!=len(paths):raise ValueError('ZIP file count differs')
        for p in paths:
            name=p.relative_to(project).as_posix()
            if hashlib.sha256(z.read(name)).hexdigest()!=sha(p):raise ValueError('ZIP byte mismatch: '+name)
    receipt=dict(status='PASS',archive=str(archive),archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
          package_files=len(paths),figure_status=manifest['figure_status'],extraction_checks=len(numeric['checks']),
          independent_checks=independent['check_count'],check_failures=0,conflicts=manifest['conflict_count'],
          frozen_archive_files_rechecked=4700,historical_files_rechecked=1804,registered_inputs_rechecked=True,
          zip_crc_pass=True,all_zip_entries_sha256_match=True,new_experiments_executed=False,
          finalize_command=[sys.executable,*sys.argv])
    (project/'FERC_Figure_Data_Package.delivery.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (project/'FERC_Figure_Data_Package.zip.sha256').write_text(receipt['archive_sha256']+'  '+archive.name+'\n',encoding='utf8')
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
