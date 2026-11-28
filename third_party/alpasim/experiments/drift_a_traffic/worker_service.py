"""HTTP transport and transactional publication for the traffic worker."""
import argparse
import json
import traceback

import torch
from http.server import BaseHTTPRequestHandler, HTTPServer

from runtime_check_policy import extra_checks_disabled, policy_record, request_scope


class Worker:
    def write(self,name,data):
        p=self.output/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

    def emit(self,event,**values):
        with (self.output/'audit.jsonl').open('a') as f:f.write(json.dumps(dict(event=event,**values),allow_nan=False)+'\n')

    def commit(self,body):
        session=body['session_id'];p=self.pending.get(session)
        if not p or p['token']!=body['preparation_token']:raise ValueError('Unknown publication token')
        result=p['result'];selected=int(body.get('candidate_id',result['candidate_id']))
        candidate=next((x for x in result['normal_candidates'] if x['candidate_id']==selected),None)
        if candidate is None:raise ValueError('Publication selected an unprepared candidate')
        with request_scope(body['runtime_check_policy']):
            if result['runtime_check_policy']['relaxed'] and not extra_checks_disabled():raise ValueError('Cannot downgrade relaxed publication')
            result.update(candidate_id=selected,positions=candidate['positions'],yaws=candidate['yaws'],runtime_check_policy=policy_record())
        self.last_output[session]=result;self.last_commit[session]=p['anchor'];del self.pending[session]
        record={k:v for k,v in result.items() if k!='normal_candidates'}
        self.write(str(p['folder'].relative_to(self.output)/'publication.json'),record)
        self.emit('inference_complete',session_id=session,**record)
        return dict(status='committed', backend=result['backend'])

    def abort(self,body):
        p=self.pending.get(body['session_id'])
        if p and p['token']==body['preparation_token']:del self.pending[body['session_id']]
        return dict(status='aborted')


def serve(worker_type):
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    torch.set_num_threads(2)
    worker = worker_type(args.output)
    backend = worker.metadata['backend']

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path!='/health':self.send_error(404);return
            self.send_response(200);self.end_headers();self.wfile.write(json.dumps(dict(status='ready',backend=backend,model=worker.metadata)).encode())
        def do_POST(self):
            try:
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                method={'/infer':worker.infer,'/commit':worker.commit,'/abort':worker.abort}.get(self.path)
                if method is None:self.send_error(404);return
                result=method(body);data=json.dumps(result,allow_nan=False).encode()
                self.send_response(200);self.end_headers();self.wfile.write(data)
            except Exception as exc:
                traceback.print_exc();worker.emit('technical_error',error=repr(exc),traceback=traceback.format_exc())
                self.send_error(500,str(exc))
    server=HTTPServer(('127.0.0.1',0),Handler)
    worker.write('ready.json',dict(port=server.server_port,backend=backend))
    server.serve_forever()
