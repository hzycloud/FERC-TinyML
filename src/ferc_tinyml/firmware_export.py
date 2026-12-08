"""Export the sealed PyTorch INT8 network to integer-only C arrays."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.ao import quantization as tq

from .data import sha256, verify_file
from .models import TinyMultiExit, prepare_qat_model, convert_int8

Q31 = 1 << 31


def _artifact_sha256(path):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix in {'.c', '.h', '.json'}:
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def _verify_run(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest.get('status')!='COMPLETED':
        raise ValueError('P2 run is not complete')
    for name,digest in manifest.get('artifacts',{}).items():
        verify_file(directory/name,digest)
    return manifest


def _load_quantized(p2_dir):
    checkpoint=torch.load(p2_dir/'qat.pt',map_location='cpu',weights_only=True)
    qat=prepare_qat_model(TinyMultiExit(**checkpoint['spec']),'onednn')
    qat.load_state_dict(checkpoint['state_dict'])
    qat.eval()
    qat.apply(tq.disable_observer)
    return convert_int8(qat).eval()


def _requantize(acc,multiplier,zero_point):
    product=int(acc)*int(multiplier)
    value=((product+(1<<30))>>31 if product>=0
           else -(((-product)+(1<<30))>>31))
    return min(255,max(0,value+int(zero_point)))


def _manual_conv(input_q,layer,input_scale,input_zero):
    weight=layer.weight().int_repr().numpy().astype(np.int32)
    scales=np.asarray(layer.weight().q_per_channel_scales(),dtype=np.float64)
    output_scale=float(layer.scale); output_zero=int(layer.zero_point)
    bias=np.asarray(layer.bias().detach(),dtype=np.float64)
    batch,in_channels,height,width=input_q.shape
    out_channels,_,_,kernel=weight.shape
    pad=kernel//2
    out_width=(width+2*pad-kernel)//2+1
    result=np.empty((batch,out_channels,1,out_width),dtype=np.uint8)
    multipliers=np.rint(input_scale*scales/output_scale*Q31).astype(np.int64)
    biases=np.rint(bias/(input_scale*scales)).astype(np.int64)
    padded=np.pad(input_q,((0,0),(0,0),(0,0),(pad,pad)),constant_values=input_zero)
    for b in range(batch):
        for o in range(out_channels):
            for x in range(out_width):
                acc=int(biases[o])
                for c in range(in_channels):
                    for k in range(kernel):
                        acc+=(int(padded[b,c,0,2*x+k])-input_zero)*int(weight[o,c,0,k])
                result[b,o,0,x]=_requantize(acc,multipliers[o],output_zero)
    return result


def _manual_head(stage_q,layer,input_scale,input_zero):
    weight=layer.weight().int_repr().numpy().astype(np.int32)
    scales=np.asarray(layer.weight().q_per_channel_scales(),dtype=np.float64)
    output_scale=float(layer.scale); output_zero=int(layer.zero_point)
    bias=np.asarray(layer.bias().detach(),dtype=np.float64)
    batch,channels,_,width=stage_q.shape
    pooled=np.empty((batch,channels),dtype=np.uint8)
    for b in range(batch):
        for c in range(channels):
            pooled[b,c]=min(255,(int(stage_q[b,c,0].sum())+width//2)//width)
    multipliers=np.rint(input_scale*scales/output_scale*Q31).astype(np.int64)
    biases=np.rint(bias/(input_scale*scales)).astype(np.int64)
    result=np.empty((batch,6),dtype=np.uint8)
    for b in range(batch):
        for o in range(6):
            acc=int(biases[o])
            for c in range(channels):
                acc+=(int(pooled[b,c])-input_zero)*int(weight[o,c])
            result[b,o]=_requantize(acc,multipliers[o],output_zero)
    return pooled,result


def _torch_goldens(model,inputs):
    stages,heads,pooled=[],[],[]
    with torch.inference_mode():
        current=model.quant(torch.from_numpy(inputs).unsqueeze(2))
        input_q=current.int_repr().numpy().astype(np.uint8)
        scales=[current.q_scale()]
        zero_points=[current.q_zero_point()]
        for stage,head in zip(model.stages,model.heads):
            current=stage(current)
            stages.append(current.int_repr().numpy().astype(np.uint8))
            pool=head[0](current)
            linear=head[2](head[1](pool))
            relu=head[3](linear)
            heads.append(relu.int_repr().numpy().astype(np.uint8))
            pooled.append(pool.int_repr().numpy().astype(np.uint8))
            scales.append(current.q_scale())
            zero_points.append(current.q_zero_point())
    return input_q,stages,pooled,heads,scales,zero_points


def _build_data(model,export_dir,golden_count):
    source=np.load(Path(export_dir)/'golden.npz',allow_pickle=False)
    inputs=source['inputs'][:golden_count].astype(np.float32)
    input_q,stages,pooled,heads,scales,zero_points=_torch_goldens(model,inputs)
    layers=[]
    manual_stages,manual_heads=[],[]
    current=input_q
    for i,(stage,head) in enumerate(zip(model.stages,model.heads)):
        conv=stage[0]; linear=head[2]
        out_scale=float(conv.scale); out_zp=int(conv.zero_point)
        conv_weights=conv.weight().int_repr().numpy().astype(np.int8)
        conv_scales=np.asarray(conv.weight().q_per_channel_scales(),dtype=np.float64)
        conv_bias=np.asarray(conv.bias().detach(),dtype=np.float64)
        conv_mult=np.rint(scales[i]*conv_scales/out_scale*Q31).astype(np.int64)
        conv_bias_i=np.rint(conv_bias/(scales[i]*conv_scales)).astype(np.int64)
        head_scale=float(linear.scale); head_zp=int(linear.zero_point)
        head_weights=linear.weight().int_repr().numpy().astype(np.int8)
        head_scales=np.asarray(linear.weight().q_per_channel_scales(),dtype=np.float64)
        head_bias=np.asarray(linear.bias().detach(),dtype=np.float64)
        head_mult=np.rint(out_scale*head_scales/head_scale*Q31).astype(np.int64)
        head_bias_i=np.rint(head_bias/(out_scale*head_scales)).astype(np.int64)
        if (conv_mult.max()>=Q31 or head_mult.max()>=Q31 or
            np.abs(conv_bias_i).max()>2**31-1 or np.abs(head_bias_i).max()>2**31-1):
            raise ValueError('Fixed-point parameter exceeds int32 Q31 range')
        manual_stages.append(_manual_conv(current,conv,scales[i],zero_points[i]))
        p,h=_manual_head(manual_stages[-1],linear,out_scale,out_zp)
        manual_heads.append(h)
        current=manual_stages[-1]
        layers.append(dict(index=i,
            input_shape=list(current.shape[1:]),
            conv_weight=conv_weights.tolist(),
            conv_multiplier_q31=conv_mult.tolist(),
            conv_bias_int32=conv_bias_i.tolist(),
            input_scale=float(scales[i]),input_zero_point=int(zero_points[i]),
            output_scale=out_scale,output_zero_point=out_zp,
            pool_width=int(stages[i].shape[-1]),
            linear_weight=head_weights.tolist(),
            linear_multiplier_q31=head_mult.tolist(),
            linear_bias_int32=head_bias_i.tolist(),
            head_scale=head_scale,head_zero_point=head_zp))
    stage_error=max(
        (int(np.max(np.abs(manual.astype(np.int16)-expected.astype(np.int16))))
         for manual,expected in zip(manual_stages,stages)),default=0)
    head_error=max(
        (int(np.max(np.abs(manual.astype(np.int16)-expected.astype(np.int16))))
         for manual,expected in zip(manual_heads,heads)),default=0)
    manual_labels=np.argmax(np.stack(manual_heads,axis=1),axis=2)
    torch_labels=np.argmax(np.stack(heads,axis=1),axis=2)
    return dict(
        inputs=input_q,stages=manual_stages,heads=manual_heads,
        input_scale=float(scales[0]),input_zero_point=int(zero_points[0]),
        layers=layers,source_inputs=inputs,
        labels=manual_labels,
        golden_prediction_agreement=float((manual_labels==torch_labels).mean()),
        max_reference_error=max(stage_error,head_error),
        stage_reference_max_error=stage_error,
        head_reference_max_error=head_error)


def _c_array(dtype,name,value,shape):
    numpy_dtype={'int8_t':np.int8,'uint8_t':np.uint8,
                 'int32_t':np.int32,'uint32_t':np.uint32}[dtype]
    flat=np.asarray(value,dtype=numpy_dtype).reshape(-1)
    rows=[]
    for start in range(0,len(flat),16):
        rows.append('  '+', '.join(str(int(v)) for v in flat[start:start+16]))
    ctype={'int8_t':'const int8_t','uint8_t':'const uint8_t',
           'int32_t':'const int32_t','uint32_t':'const uint32_t'}[dtype]
    return f"{ctype} {name}[{len(flat)}] = {{\n"+',\n'.join(rows)+'\n};\n'


def _write_model_header(path,spec,model_data):
    stage_widths=[layer['pool_width'] for layer in model_data['layers']]
    declarations=[]
    for i,layer in enumerate(model_data['layers']):
        declarations.append(
            f"#define FERC_STAGE{i}_WEIGHT_COUNT "
            f"{np.asarray(layer['conv_weight']).size}\n"
            f"#define FERC_HEAD{i}_WEIGHT_COUNT "
            f"{np.asarray(layer['linear_weight']).size}\n")
    path.write_text(f'''#ifndef FERC_MODEL_DATA_H
#define FERC_MODEL_DATA_H
#include <stdint.h>
#define FERC_INPUT_CHANNELS {spec['in_channels']}
#define FERC_INPUT_WIDTH {spec['window']}
#define FERC_INPUT_VALUES {spec['in_channels']*spec['window']}
#define FERC_CLASSES {spec['classes']}
#define FERC_EXITS 3
#define FERC_STAGE0_CHANNELS {spec['channels'][0]}
#define FERC_STAGE0_WIDTH {stage_widths[0]}
#define FERC_STAGE1_CHANNELS {spec['channels'][1]}
#define FERC_STAGE1_WIDTH {stage_widths[1]}
#define FERC_STAGE2_CHANNELS {spec['channels'][2]}
#define FERC_STAGE2_WIDTH {stage_widths[2]}
#define FERC_INPUT_ZERO_POINT {model_data['input_zero_point']}
{''.join(declarations)}extern const int8_t ferc_stage0_weight[]; extern const int32_t ferc_stage0_bias[];
extern const int32_t ferc_stage0_multiplier[];
extern const int8_t ferc_stage1_weight[]; extern const int32_t ferc_stage1_bias[];
extern const int32_t ferc_stage1_multiplier[];
extern const int8_t ferc_stage2_weight[]; extern const int32_t ferc_stage2_bias[];
extern const int32_t ferc_stage2_multiplier[];
extern const int8_t ferc_head0_weight[]; extern const int32_t ferc_head0_bias[];
extern const int32_t ferc_head0_multiplier[];
extern const int8_t ferc_head1_weight[]; extern const int32_t ferc_head1_bias[];
extern const int32_t ferc_head1_multiplier[];
extern const int8_t ferc_head2_weight[]; extern const int32_t ferc_head2_bias[];
extern const int32_t ferc_head2_multiplier[];
extern const uint8_t ferc_head_output_zero[3];
#endif
''')


def _write_model_source(path,model_data):
    chunks=['#include "model_data.h"\n']
    for layer in model_data['layers']:
        i=layer['index']
        conv=np.asarray(layer['conv_weight'])
        chunks.append(_c_array('int8_t',f'ferc_stage{i}_weight',conv,conv.shape))
        chunks.append(_c_array('int32_t',f'ferc_stage{i}_bias',layer['conv_bias_int32'],(len(layer['conv_bias_int32']),)))
        chunks.append(_c_array('int32_t',f'ferc_stage{i}_multiplier',layer['conv_multiplier_q31'],(len(layer['conv_multiplier_q31']),)))
        linear=np.asarray(layer['linear_weight'])
        chunks.append(_c_array('int8_t',f'ferc_head{i}_weight',linear,linear.shape))
        chunks.append(_c_array('int32_t',f'ferc_head{i}_bias',layer['linear_bias_int32'],(len(layer['linear_bias_int32']),)))
        chunks.append(_c_array('int32_t',f'ferc_head{i}_multiplier',layer['linear_multiplier_q31'],(len(layer['linear_multiplier_q31']),)))
    zps=np.array([layer['head_zero_point'] for layer in model_data['layers']],dtype=np.uint8)
    chunks.append('const uint8_t ferc_head_output_zero[3] = {'+','.join(map(str,zps.tolist()))+'};\n')
    path.write_text(''.join(chunks))


def _write_golden_source(header,source,model_data):
    inputs=model_data['inputs']; arrays=[]
    header.write_text(f'''#ifndef FERC_GOLDEN_DATA_H
#define FERC_GOLDEN_DATA_H
#include "model_data.h"
#include <stdint.h>
#define FERC_GOLDEN_COUNT {len(inputs)}
extern const uint8_t ferc_golden_inputs[];
extern const uint8_t ferc_golden_stage0[];
extern const uint8_t ferc_golden_stage1[];
extern const uint8_t ferc_golden_stage2[];
extern const uint8_t ferc_golden_head0[];
extern const uint8_t ferc_golden_head1[];
extern const uint8_t ferc_golden_head2[];
extern const uint8_t ferc_golden_labels[];
#endif
''')
    arrays.append(_c_array('uint8_t','ferc_golden_inputs',inputs,inputs.shape))
    for i,value in enumerate(model_data['stages']):
        arrays.append(_c_array('uint8_t',f'ferc_golden_stage{i}',value,value.shape))
    for i,value in enumerate(model_data['heads']):
        arrays.append(_c_array('uint8_t',f'ferc_golden_head{i}',value,value.shape))
    labels=np.argmax(np.stack(model_data['heads'],axis=1),axis=2).astype(np.uint8)
    arrays.append(_c_array('uint8_t','ferc_golden_labels',labels,labels.shape))
    source.write_text('#include "golden_data.h"\n'+''.join(arrays))


def export_firmware(p2_dir,output_dir,golden_count=4):
    p2_dir=Path(p2_dir); output_dir=Path(output_dir)
    manifest=_verify_run(p2_dir)
    qmodel=_load_quantized(p2_dir)
    model_data=_build_data(qmodel,p2_dir/'export',golden_count)
    output_dir.mkdir(parents=True,exist_ok=True)
    _write_model_header(output_dir/'model_data.h',qmodel.spec,model_data)
    _write_model_source(output_dir/'model_data.c',model_data)
    _write_golden_source(output_dir/'golden_data.h',output_dir/'golden_data.c',model_data)
    arrays=[np.asarray(layer[key]) for layer in model_data['layers']
            for key in ('conv_weight','linear_weight')]
    metadata=dict(source_run=p2_dir.name,source_revision=manifest['commit'],
        source_model_sha256=sha256(p2_dir/'export'/'quantization.json'),
        source_spec=qmodel.spec,golden_count=golden_count,
        golden_input_shape=list(model_data['inputs'].shape),
        input_scale=model_data['input_scale'],
        input_zero_point=model_data['input_zero_point'],
        max_reference_error=model_data['max_reference_error'],
        golden_prediction_agreement=model_data['golden_prediction_agreement'],
        stage_reference_max_error=model_data['stage_reference_max_error'],
        head_reference_max_error=model_data['head_reference_max_error'],
        tensor_bytes=int(sum(a.size for a in arrays)),
        firmware_arithmetic='integer_only',float_ops=[],
        scope='normalized quantized input; three evidence exits; controller not included',
        artifacts={})
    for path in ('model_data.h','model_data.c','golden_data.h','golden_data.c'):
        metadata['artifacts'][path]=_artifact_sha256(output_dir/path)
    (output_dir/'manifest.json').write_text(
        json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    metadata['golden_input_shape']=list(model_data['inputs'].shape)
    return metadata
