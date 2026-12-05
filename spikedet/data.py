import json
import math
import random
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import yaml
from .augment import Compose, Mosaic, CopyPaste, RandomPerspective, MixUp, RandomHSV, RandomFlip, LetterBox
from .instances import Instances
from .ops import resample_segments, segments2boxes


def dataset_config(path):
    with Path(path).open() as f:
        cfg = yaml.safe_load(f)
    cfg['path'] = Path(cfg.get('path', '.')).expanduser().resolve()
    names = cfg['names']
    cfg['names'] = [names[i] for i in range(len(names))] if isinstance(names, dict) else names
    cfg['nc'] = len(cfg['names'])
    return cfg


def image_paths(root, source):
    result = []
    for item in source if isinstance(source, list) else [source]:
        p = Path(item)
        if not p.is_absolute():
            p = root/p
        if p.is_dir():
            result.extend(f.resolve() for f in p.rglob('*') if f.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp'))
        elif p.suffix == '.txt':
            for line in p.read_text().splitlines():
                if line.strip():
                    f = Path(line.strip())
                    result.append((p.parent/f).resolve() if not f.is_absolute() else f)
        else:
            result.append(p.resolve())
    result = sorted(result)
    if not result or not all(p.is_file() for p in result):
        raise FileNotFoundError(f'Image list contains missing files: {source}')
    return result


def label_path(image):
    parts = list(image.parts)
    if 'images' not in parts:
        raise ValueError(f'Expected images/ and labels/ directories: {image}')
    parts[len(parts)-1-parts[::-1].index('images')] = 'labels'
    return Path(*parts).with_suffix('.txt')


class DetectionDataset(Dataset):
    def __init__(self, config, split='train', imgsz=640, batch=16, augment=False, rect=False, hyp=None):
        self.data = dataset_config(config) if not isinstance(config, dict) else config
        self.files = image_paths(self.data['path'], self.data[split])
        self.imgsz, self.augment, self.rect = imgsz, augment, rect
        self.buffer = list(range(len(self.files)))
        self.hyp = hyp or {}
        self.batch_shapes = None
        if rect:
            shape_lookup = {}
            annotations = self.data.get('annotations')
            ann = self.data['path']/annotations if annotations else self.data['path']/'annotations/instances_val2017.json'
            if ann.is_file():
                shape_lookup = {Path(v['file_name']).name:(v['height'],v['width']) for v in json.loads(ann.read_text())['images']}
            shapes = []
            for file in self.files:
                shape = shape_lookup.get(file.name)
                if shape is None:
                    with Image.open(file) as im:
                        shape = (im.height, im.width)
                shapes.append(shape)
            shapes = np.asarray(shapes)
            ratios = shapes[:,0]/shapes[:,1]
            order = ratios.argsort()
            self.files = [self.files[i] for i in order]
            ratios = ratios[order]
            batch_id = np.floor(np.arange(len(self.files))/batch).astype(int)
            out_shapes = np.ones((batch_id[-1]+1,2))
            for i in range(len(out_shapes)):
                lo,hi = ratios[batch_id==i].min(),ratios[batch_id==i].max()
                if hi < 1:
                    out_shapes[i] = [hi,1]
                elif lo > 1:
                    out_shapes[i] = [1,1/lo]
            self.batch_shapes = (np.ceil(out_shapes*imgsz/32+0.5)*32).astype(int)[batch_id]
        self.build_transforms()

    def build_transforms(self, close_mosaic=False):
        h = self.hyp
        if not self.augment:
            self.transforms = LetterBox((self.imgsz,self.imgsz), scaleup=False)
            return
        mosaic = Mosaic(self,self.imgsz,p=0. if close_mosaic else h.get('mosaic',1.))
        affine = RandomPerspective(degrees=h.get('degrees',0.),translate=h.get('translate',.1),scale=h.get('scale',.5),shear=h.get('shear',0.),perspective=0.,pre_transform=LetterBox((self.imgsz,self.imgsz)))
        pre = Compose([mosaic,CopyPaste(p=0. if close_mosaic else h.get('copy_paste',.1)),affine])
        self.transforms = Compose([pre,MixUp(self,pre_transform=pre,p=0. if close_mosaic else h.get('mixup',0.)),RandomHSV(hgain=h.get('hsv_h',.015),sgain=h.get('hsv_s',.7),vgain=h.get('hsv_v',.4)),RandomFlip(p=h.get('flipud',0.),direction='vertical'),RandomFlip(p=h.get('fliplr',.5),direction='horizontal')])

    def __len__(self):
        return len(self.files)

    def get_image_and_label(self, index):
        file = self.files[index]
        im = cv2.imread(str(file))
        if im is None:
            raise ValueError(f'Unreadable image: {file}')
        h0,w0 = im.shape[:2]
        ratio = self.imgsz/max(h0,w0)
        if ratio != 1:
            interpolation = cv2.INTER_LINEAR if self.augment or ratio>1 else cv2.INTER_AREA
            im = cv2.resize(im,(min(math.ceil(w0*ratio),self.imgsz),min(math.ceil(h0*ratio),self.imgsz)),interpolation=interpolation)
        label = label_path(file)
        rows = [list(map(float,line.split())) for line in label.read_text().splitlines() if line.strip()] if label.is_file() else []
        segments = np.zeros((0,1000,2),dtype=np.float32)
        if rows and any(len(r)>6 for r in rows):
            if not all(len(r)>6 and (len(r)-1)%2==0 for r in rows):
                raise ValueError(f'Mixed or invalid polygon labels: {label}')
            polygons = [np.asarray(r[1:],dtype=np.float32).reshape(-1,2) for r in rows]
            boxes = segments2boxes(polygons)
            cls = np.asarray([r[0] for r in rows],dtype=np.float32).reshape(-1,1)
            segments = np.stack(resample_segments(polygons,1000))
        else:
            targets = np.asarray(rows,dtype=np.float32).reshape(-1,5)
            cls, boxes = targets[:,:1],targets[:,1:]
        if len(cls) and (cls.min()<0 or cls.max()>=self.data['nc'] or not np.isfinite(boxes).all() or boxes.min()<0 or boxes.max()>1):
            raise ValueError(f'Invalid normalized labels: {label}')
        result = dict(img=im,cls=cls,instances=Instances(boxes,segments=segments,bbox_format='xywh',normalized=True),im_file=str(file),ori_shape=(h0,w0),resized_shape=im.shape[:2],ratio_pad=(im.shape[0]/h0,im.shape[1]/w0))
        if self.batch_shapes is not None:
            result['rect_shape'] = self.batch_shapes[index]
        return result

    def __getitem__(self,index):
        labels = self.transforms(self.get_image_and_label(index))
        instances = labels.pop('instances')
        h,w = labels['img'].shape[:2]
        instances.convert_bbox('xywh')
        instances.normalize(w,h)
        labels['bboxes'] = torch.from_numpy(instances.bboxes.copy())
        labels['cls'] = torch.from_numpy(labels['cls'].copy())
        labels['img'] = torch.from_numpy(np.ascontiguousarray(labels['img'][:,:,::-1].transpose(2,0,1)))
        return labels


def collate(batch):
    result = dict(img=torch.stack([x['img'] for x in batch]),cls=torch.cat([x['cls'] for x in batch]),bboxes=torch.cat([x['bboxes'] for x in batch]),batch_idx=torch.cat([torch.full((len(x['cls']),),i,dtype=torch.float32) for i,x in enumerate(batch)]))
    for key in ('im_file','ori_shape','ratio_pad'):
        result[key] = [x.get(key) for x in batch]
    return result


def seed_worker(worker):
    seed = torch.initial_seed()%2**32
    np.random.seed(seed)
    random.seed(seed)
    cv2.setNumThreads(0)


def dataloader(dataset,batch=16,workers=8,shuffle=False,sampler=None,seed=0):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=batch,shuffle=shuffle and sampler is None,sampler=sampler,num_workers=workers,collate_fn=collate,pin_memory=True,worker_init_fn=seed_worker,generator=generator)
