import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.ops import nms
from tqdm import tqdm
from .ops import xywh2xyxy, xyxy2xywh, scale_boxes
from .model import load_model
from .data import DetectionDataset, dataloader
from .augment import LetterBox

COCO_CATEGORY_IDS = [1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90]


def suppress(prediction, conf=.001, iou=.7, max_det=300, multi_label=True):
    prediction = prediction[0] if isinstance(prediction, tuple) else prediction
    results = []
    for image in prediction.transpose(1,2):
        image = image[image[:,4:].amax(1)>conf]
        boxes = xywh2xyxy(image[:,:4])
        if multi_label:
            i,j = torch.where(image[:,4:]>conf)
            candidates = torch.cat((boxes[i],image[i,j+4,None],j[:,None].float()),1)
        else:
            scores,cls = image[:,4:].max(1,keepdim=True)
            candidates = torch.cat((boxes,scores,cls.float()),1)
            candidates = candidates[scores.view(-1)>conf]
        candidates = candidates[candidates[:,4].argsort(descending=True)[:30000]]
        keep = nms(candidates[:,:4]+candidates[:,5:6]*7680,candidates[:,4],iou)[:max_det]
        results.append(candidates[keep])
    return results


@torch.inference_mode()
def evaluate(model, data, device='cuda:0', batch=16, imgsz=640, workers=8, output='runs/val', mode='temporal'):
    if isinstance(model,(str,Path)):
        model = load_model(model,device)
    model.to(device).float().eval().set_inference_mode(mode)
    dataset = DetectionDataset(data,'val',imgsz,batch,rect=True)
    if dataset.data['nc'] != model.nc:
        raise ValueError('Dataset class count does not match checkpoint')
    root = dataset.data['path']
    annotation = root/dataset.data.get('annotations','annotations/instances_val2017.json')
    if not annotation.is_file():
        raise FileNotFoundError(f'COCO-format validation annotations required: {annotation}')
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(str(annotation))
    ids = {Path(v['file_name']).name:v['id'] for v in gt.imgs.values()}
    category_ids = dataset.data.get('category_ids')
    if category_ids is None:
        category_ids = COCO_CATEGORY_IDS if model.nc==80 and sorted(gt.cats)==COCO_CATEGORY_IDS else sorted(gt.cats)
    if len(category_ids) != model.nc:
        raise ValueError('category_ids must map each YOLO class to a COCO category ID')
    predictions, seen = [], []
    for samples in tqdm(dataloader(dataset,batch,workers),desc=f'SpikeDet-{model.scale.upper()} {mode}'):
        images = samples['img'].to(device).float()/255
        detections = suppress(model(images))
        for index,det in enumerate(detections):
            image_id = ids[Path(samples['im_file'][index]).name]
            seen.append(image_id)
            scale_boxes(images.shape[2:],det[:,:4],samples['ori_shape'][index],samples['ratio_pad'][index])
            boxes = xyxy2xywh(det[:,:4])
            boxes[:,:2] -= boxes[:,2:]/2
            for detection, box in zip(det.cpu().tolist(), boxes.cpu().tolist()):
                predictions.append(dict(image_id=image_id,category_id=category_ids[int(detection[5])],bbox=[round(v,3) for v in box],score=round(detection[4],5)))
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    (output/'predictions.json').write_text(json.dumps(predictions))
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = dict(images=list(gt.imgs.values()),categories=list(gt.cats.values()),annotations=[])
        dt.createIndex()
    evaluation = COCOeval(gt,dt,'bbox')
    evaluation.params.imgIds = seen
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    results = dict(images=len(seen),inference_mode=mode,steps=model.steps,AP=float(evaluation.stats[0]),AP50=float(evaluation.stats[1]),coco_stats=evaluation.stats.tolist())
    (output/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
    return results


@torch.inference_mode()
def predict(weights, source, output='runs/predict', device='cuda:0', imgsz=640, conf=.25, iou=.7):
    model = load_model(weights,device)
    source = Path(source)
    files = sorted(p for p in source.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp')) if source.is_dir() else [source]
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    records = []
    for file in tqdm(files):
        original = cv2.imread(str(file))
        if original is None:
            raise ValueError(f'Unreadable image: {file}')
        image = LetterBox((imgsz,imgsz),auto=True,stride=32)(image=original)
        tensor = torch.from_numpy(np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1))).unsqueeze(0).to(device).float()/255
        detections = suppress(model(tensor),conf,iou,multi_label=False)[0]
        scale_boxes(image.shape[:2],detections[:,:4],original.shape[:2])
        rows = []
        for x1,y1,x2,y2,score,cls in detections.cpu().tolist():
            label = model.names[int(cls)]
            cv2.rectangle(original,(round(x1),round(y1)),(round(x2),round(y2)),(0,180,255),2)
            cv2.putText(original,f'{label} {score:.2f}',(round(x1),max(round(y1)-5,12)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,180,255),1)
            rows.append(dict(box=[x1,y1,x2,y2],confidence=score,class_id=int(cls),class_name=label))
        target = output/(file.relative_to(source) if source.is_dir() else file.name)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(target),original):
            raise OSError(f'Failed to write image: {target}')
        records.append(dict(image=str(file),detections=rows))
    (output/'detections.json').write_text(json.dumps(records,indent=2)+'\n')
    return records
