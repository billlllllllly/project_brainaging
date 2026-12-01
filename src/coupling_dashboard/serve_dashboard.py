"""Serve the coupling dashboard on loopback only; no uploads or CDN calls.

python serve_dashboard.py --open
"""
from pathlib import Path
import argparse
import csv
import gzip
import io
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote
import webbrowser

import numpy as np
from .group_statistics import GROUPS, age_groups, build_report, export_texts, EXPORTS
from .voxel_ecdf import summarize_voxel_ecdf
from .subject_distributions import summarize_subject_means
from .normal_qq import normal_qq
from .validation import validate_results
from .associations import scalar_stats

ROOT = Path(__file__).resolve().parent
AUDIT_FILE = Path('voxel_coverage_results') / 'subject_coverage_audit.csv'


class AnalysisStore:
    def __init__(self, results, coverage_audit=None):
        self.root = results = Path(results)
        self.validation = validate_results(results)
        self.overview = json.loads((results/'overview.json').read_text(encoding='utf-8'))
        self.subjects = self.overview['subjects']
        self.age_bins = age_groups([s['age'] for s in self.subjects])
        self.meta = self.overview['meta']
        self.tracts = {tract['label']:tract for tract in self.overview['tracts']}
        self.matrix = np.load(results/'coupling_matrix.npy', mmap_mode='r')
        self.coords = np.load(results/'voxel_coordinates.npy')
        self.labels = np.load(results/'voxel_labels.npy')
        with np.load(results/'voxel_statistics.npz') as arrays:
            self.stats = {key:arrays[key] for key in arrays.files}
        with np.load(results/'tract_values.npz') as arrays:
            self.tract_values = {key:arrays[key] for key in arrays.files}
        self.tract_positions = {int(label):i for i,label in enumerate(self.tract_values['labels'])}
        self.group_report = build_report(self.overview, self.tract_values)
        self.group_report['meta']['source_sha256'] = {name:self.validation['files'][name]
                                                     for name in ('overview.json','tract_values.npz')}
        self.group_tracts = {tract['label']:tract for tract in self.group_report['tracts']}
        self.group_downloads = export_texts(self.group_report)
        self.tract_ecdf_cache = {}
        self.subject_mean_cache = {}
        self.voxel_count_qq = self.coverage_qq(coverage_audit)
        self.lookup = {tuple(int(x) for x in coord):i for i,coord in enumerate(self.coords)}
        self.age_grid = np.linspace(self.meta['age_min'],self.meta['age_max'],100)
        if self.matrix.shape != (len(self.subjects),len(self.coords)):
            raise ValueError('Stored subject/voxel dimensions do not agree')
        rows = []
        for i, coord in enumerate(self.coords):
            s = scalar_stats(self.stats, i)
            rows.append([i,*map(int,coord),int(self.labels[i]),
                         *[s[key] for key in ('mean','slope10','r','p','q')]])
        self.spatial = json.dumps(dict(shape=self.meta['shape'],affine=self.meta['affine'],voxels=rows),
                                  separators=(',',':'),allow_nan=False).encode('utf-8')
        self.spatial_gzip = gzip.compress(self.spatial,compresslevel=5)

    def close(self):
        self.matrix._mmap.close()

    def coverage_qq(self, coverage_audit):
        candidates = (coverage_audit,) if coverage_audit is not None else dict.fromkeys(
            (self.root/'subject_coverage_audit.csv', self.root.resolve().parent.parent / AUDIT_FILE,
             ROOT.parents[1] / AUDIT_FILE)
        )
        for audit in candidates:
            if not audit.is_file():
                continue
            with audit.open(encoding='utf-8-sig', newline='') as stream:
                records = list(csv.DictReader(stream))
                rows = {row['subject_id']: row for row in records}
            if len(rows) != len(records):
                raise ValueError('Coverage audit has duplicate subject IDs')
            if all(s['id'] in rows and float(rows[s['id']]['age']) == s['age'] for s in self.subjects):
                return normal_qq([int(rows[s['id']]['finite_nonzero_voxels']) for s in self.subjects])
        return None

    def fit(self, stats):
        x = (self.age_grid-65)/10
        pred = stats['intercept65']+stats['slope10']*x
        se = np.sqrt(np.maximum(0,stats['cov00']+2*x*stats['cov01']+x*x*stats['cov11']))
        return dict(age=self.age_grid.tolist(),pred=pred.tolist(),lower=(pred-1.959963984540054*se).tolist(),upper=(pred+1.959963984540054*se).tolist())

    def tract(self,label,metric):
        if label not in self.tracts or metric not in ('mean','median'):
            raise KeyError('Unknown tract or metric')
        tract=self.tracts[label]
        stats=tract['stats'][metric]
        values=self.tract_values[metric][:,self.tract_positions[label]]
        return dict(label=label,name=tract['name'],metric=metric,stats=stats,
                    age_groups=self.group_tracts[label]['metrics'][metric],
                    voxel_ecdf=self.tract_ecdf(label),
                    subject_mean_distribution=self.subject_means(label),
                    normal_qq=dict(coupling=normal_qq(values),
                                   groups=[dict(group=name, **normal_qq(values[self.age_bins == i]))
                                           for i, name in enumerate(GROUPS)],
                                   coverage=self.voxel_count_qq),
                    values=values.tolist(),fit=self.fit(stats))

    def subject_means(self, label):
        if label not in self.tracts:
            raise KeyError('Unknown tract')
        if label not in self.subject_mean_cache:
            self.subject_mean_cache[label] = summarize_subject_means(
                self.tract_values['mean'][:, self.tract_positions[label]],
                [s['age'] for s in self.subjects])
        return self.subject_mean_cache[label]

    def tract_ecdf(self, label):
        if label not in self.tracts:
            raise KeyError('Unknown tract')
        if label not in self.tract_ecdf_cache:
            columns = np.flatnonzero(self.labels == label)
            self.tract_ecdf_cache[label] = summarize_voxel_ecdf(
                self.matrix[:, columns], [s['age'] for s in self.subjects])
        return self.tract_ecdf_cache[label]

    def voxel(self,index):
        if not 0 <= index < len(self.coords):
            raise KeyError('Voxel outside common mask')
        stats = scalar_stats(self.stats, index)
        ijk = self.coords[index].astype(int)
        xyz=(np.asarray(self.meta['affine'])@np.r_[ijk,1])[:3]
        label=int(self.labels[index])
        return dict(index=index,ijk=ijk.tolist(),xyz_mm=xyz.tolist(),label=label,
                    name=self.tracts[label]['name'] if label else 'JHU 未標記的共同白質位置',
                    stats=stats,values=np.asarray(self.matrix[:,index],dtype=float).tolist(),fit=self.fit(stats))


def make_handler(store, web_root):
    downloads = {
        'tract_age_associations.csv','subject_tract_features.csv','voxel_age_associations.csv',
        'voxel_age_slope_per10y.nii','voxel_age_q_fdr.nii','voxel_age_pearson_r.nii',
        'voxel_mean_coupling.nii','voxel_age_p_hc3.nii','voxel_age_q_lt005_mask.nii',
        'voxel_valid_n.nii','analysis_settings.json','subject_mean_plots.zip','analysis_report.md',
        'normal_qq_summary.csv','validation_manifest.json'}
    downloads.update(EXPORTS)

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self,content,content_type,status=200,extra=None):
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(content)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cache-Control','no-store')
            for key,value in (extra or {}).items():
                self.send_header(key,value)
            self.end_headers()
            self.wfile.write(content)

        def send_json(self,value,status=200):
            self.send_bytes(json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8'),'application/json; charset=utf-8',status)

        def do_GET(self):
            parsed=urlparse(self.path)
            query=parse_qs(parsed.query)
            path=unquote(parsed.path)
            try:
                if path == '/api/overview':
                    return self.send_json(store.overview)
                if path == '/api/age-groups':
                    return self.send_json(store.group_report)
                if path == '/api/spatial':
                    if 'gzip' in self.headers.get('Accept-Encoding',''):
                        return self.send_bytes(store.spatial_gzip,'application/json',extra={'Content-Encoding':'gzip','Vary':'Accept-Encoding'})
                    return self.send_bytes(store.spatial,'application/json')
                if path == '/api/tract':
                    return self.send_json(store.tract(int(query.get('label',['6'])[0]),query.get('metric',['median'])[0]))
                if path == '/api/voxel':
                    if 'index' in query:
                        index=int(query['index'][0])
                    else:
                        coord=tuple(int(query[axis][0]) for axis in ['i','j','k'])
                        if coord not in store.lookup:
                            return self.send_json({'error':'這個位置不在共同遮罩內；請選有顏色的 voxel。'},404)
                        index=store.lookup[coord]
                    return self.send_json(store.voxel(index))
                if path.startswith('/download/'):
                    name=path[len('/download/'):]
                    if name not in downloads:
                        return self.send_json({'error':'Unknown download'},404)
                    if name in store.group_downloads:
                        content_type = ('text/csv' if name.endswith('.csv') else
                                        'application/json' if name.endswith('.json') else 'text/markdown')
                        return self.send_bytes(store.group_downloads[name].encode('utf-8'),
                                               content_type+'; charset=utf-8',
                                               extra={'Content-Disposition':f'attachment; filename="{name}"'})
                    target=store.root/name
                    if not target.is_file():
                        return self.send_json({'error':'Requested output is missing; rebuild results'},404)
                    content_type='text/csv; charset=utf-8' if name.endswith('.csv') else 'application/octet-stream'
                    return self.send_bytes(target.read_bytes(),content_type,extra={'Content-Disposition':f'attachment; filename="{name}"'})
                if path == '/api/export-voxel':
                    item=store.voxel(int(query['index'][0]))
                    stream=io.StringIO(newline='')
                    writer=csv.writer(stream)
                    writer.writerow(['subject_id','age','coupling','i','j','k','label'])
                    writer.writerows([s['id'],s['age'],value,*item['ijk'],item['label']] for s,value in zip(store.subjects,item['values']))
                    return self.send_bytes(('\ufeff'+stream.getvalue()).encode('utf-8'),'text/csv; charset=utf-8',extra={'Content-Disposition':f'attachment; filename="voxel_{item["index"]}_subjects.csv"'})
                allowed={'/':'index.html','/index.html':'index.html','/app.js':'app.js','/style.css':'style.css'}
                if path not in allowed:
                    return self.send_json({'error':'Not found'},404)
                target=web_root/allowed[path]
                if not target.is_file():
                    return self.send_json({'error':'Dashboard files are not ready'},503)
                content_type=mimetypes.guess_type(str(target))[0] or 'application/octet-stream'
                return self.send_bytes(target.read_bytes(),content_type+'; charset=utf-8')
            except (KeyError,ValueError,IndexError) as error:
                return self.send_json({'error':str(error)},400)
            except (BrokenPipeError,ConnectionResetError):
                return

        def log_message(self,format,*args):
            if len(args)>1 and str(args[1]) not in ('200','304'):
                super().log_message(format,*args)
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT.parents[1]/'outputs'/'coupling_dashboard')
    parser.add_argument('--coverage-audit', type=Path, help='Optional path to subject_coverage_audit.csv')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--open',action='store_true')
    args=parser.parse_args()
    store=AnalysisStore(args.results, args.coverage_audit)
    server=None
    for port in range(args.port,args.port+10):
        try:
            server=ThreadingHTTPServer(('127.0.0.1',port),make_handler(store,ROOT/'web'))
            break
        except OSError:
            continue
    if server is None:
        raise OSError('No available local port')
    url=f'http://127.0.0.1:{server.server_address[1]}'
    print(f'Local coupling dashboard: {url}',flush=True)
    print('Data stays on this computer. Press Ctrl+C to stop.',flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        store.close()


if __name__=='__main__':
    main()
