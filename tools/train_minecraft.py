# train_minecraft.py
"""
Скрипт для обучения FCOS на датасете Minecraft
"""

import os
import sys
import argparse
from pathlib import Path

# Получаем абсолютный путь к корню mmdetection
current_dir = Path(__file__).parent.absolute()
mmdetection_dir = current_dir.parent  # tools -> mmdetection

# Добавляем путь к mmdetection в sys.path
sys.path.insert(0, str(mmdetection_dir))

from mmengine import Config
from mmengine.runner import Runner
import torch

def find_config_file(config_path):
    """Ищет конфигурационный файл по разным путям"""
    possible_paths = [
        Path(config_path),  # Относительный путь
        mmdetection_dir / config_path,  # Относительно mmdetection
        Path(config_path).absolute(),  # Абсолютный путь
    ]
    
    for path in possible_paths:
        if path.exists():
            print(f"✅ Конфиг найден: {path}")
            return path
    
    print(f"❌ Конфиг не найден по указанному пути: {config_path}")
    return None

def list_available_configs():
    """Показывает доступные конфигурации"""
    config_dir = mmdetection_dir / "configs"
    
    if not config_dir.exists():
        print(f"Директория конфигов не найдена: {config_dir}")
        return
    
    print("\nДоступные конфигурации:")
    print("=" * 50)
    
    # Ищем все конфиги FCOS
    fcos_configs = list(config_dir.rglob("*fcos*.py"))
    if fcos_configs:
        print("Конфигурации FCOS:")
        for conf in fcos_configs:
            rel_path = conf.relative_to(mmdetection_dir)
            print(f"  - {rel_path}")
    else:
        print("Конфигурации FCOS не найдены")
    
    # Ищем конфиги в fcos директории
    fcos_dir = config_dir / "fcos"
    if fcos_dir.exists():
        print(f"\nФайлы в {fcos_dir.relative_to(mmdetection_dir)}:")
        for file in fcos_dir.glob("*.py"):
            print(f"  - {file.name}")
    
    # Ищем стандартные конфиги
    print(f"\nСтандартные конфиги детекции:")
    for model_type in ["fcos", "retinanet", "faster_rcnn", "yolo"]:
        model_dir = config_dir / model_type
        if model_dir.exists():
            configs = list(model_dir.glob("*.py"))
            if configs:
                print(f"  {model_type}: {len(configs)} конфигов")

def create_default_config():
    """Создает дефолтный конфиг если его нет"""
    config_content = '''# configs/fcos/fcos_minecraft.py
_base_ = [
    '../_base_/datasets/coco_detection.py',
    '../_base_/schedules/schedule_1x.py', 
    '../_base_/default_runtime.py'
]

# Модель
model = dict(
    type='FCOS',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_output',
        num_outs=5,
        relu_before_extra_convs=True),
    bbox_head=dict(
        type='FCOSHead',
        num_classes=17,  # 17 классов Minecraft
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,
        strides=[8, 16, 32, 64, 128],
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='IoULoss', loss_weight=1.0),
        loss_centerness=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0)),
    train_cfg=dict(
        assigner=dict(
            type='MaxIoUAssigner',
            pos_iou_thr=0.5,
            neg_iou_thr=0.4,
            min_pos_iou=0,
            ignore_iof_thr=-1),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(type='nms', iou_threshold=0.5),
        max_per_img=100)
)

# Данные
dataset_type = 'CocoDataset'
data_root = 'datasets/minecraft_fcos/'

# Классы Minecraft
classes = [
    'sheep', 'pig', 'cow', 'zombie', 'chicken', 
    'creeper', 'frog', 'skeleton', 'spider', 'fox', 
    'wolf', 'goat', 'enderman', 'turtle', 'bee', 
    'llama', 'ghast'
]

metainfo = {'classes': tuple(classes)}

# Pipeline
img_scale = (512, 512)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs')
]

# Dataloaders
train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='train/_annotations.voc.json',
        data_prefix=dict(img='train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='val/_annotations.voc.json',
        data_prefix=dict(img='val/'),
        test_mode=True,
        pipeline=test_pipeline
    )
)

test_dataloader = val_dataloader.copy()
test_dataloader['dataset'] = dict(
    type=dataset_type,
    metainfo=metainfo,
    data_root=data_root,
    ann_file='test/_annotations.voc.json',
    data_prefix=dict(img='test/'),
    test_mode=True,
    pipeline=test_pipeline
)

# Evaluator
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'val/_annotations.voc.json',
    metric='bbox',
    format_only=False
)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'test/_annotations.voc.json',
    metric='bbox',
    format_only=False
)

# Оптимизатор
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='SGD',
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2)
)

# Learning rate schedule
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=500),
    dict(
        type='MultiStepLR',
        begin=0,
        end=12,
        by_epoch=True,
        milestones=[8, 11],
        gamma=0.1)
]

# Настройки тренировки
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=12,
    val_interval=1
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# Hooks
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='auto',
        rule='greater',
        max_keep_ckpts=2),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook')
)

# Mixed precision
fp16 = dict(loss_scale='dynamic')

# Random seed
randomness = dict(seed=42, deterministic=False)

# Загружаем предобученные веса
load_from = 'https://download.openmmlab.com/mmdetection/v2.0/fcos/fcos_r50_caffe_fpn_gn-head_1x_coco/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth'

# Рабочая директория
work_dir = './work_dirs/fcos_minecraft'
'''
    
    config_path = mmdetection_dir / "configs/fcos/fcos_minecraft.py"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    print(f"✅ Создан дефолтный конфиг: {config_path}")
    return config_path

def main():
    parser = argparse.ArgumentParser(
        description='Обучение FCOS на Minecraft датасете',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--config', 
                       default='configs/fcos/fcos_minecraft.py',
                       help='Путь к конфигурационному файлу')
    parser.add_argument('--work-dir', 
                       default='work_dirs/fcos_minecraft',
                       help='Рабочая директория для сохранения результатов')
    parser.add_argument('--resume-from', 
                       help='Путь к чекпоинту для возобновления обучения')
    parser.add_argument('--load-from', 
                       help='Путь к предобученным весам для инициализации')
    parser.add_argument('--gpu-ids', 
                       type=int, nargs='+', 
                       default=[0],
                       help='ID GPU для использования (например, 0 1)')
    parser.add_argument('--seed', 
                       type=int, 
                       default=42,
                       help='Seed для воспроизводимости')
    parser.add_argument('--deterministic', 
                       action='store_true',
                       help='Включить детерминированный режим')
    parser.add_argument('--create-config', 
                       action='store_true',
                       help='Создать дефолтный конфиг если его нет')
    parser.add_argument('--list-configs', 
                       action='store_true',
                       help='Показать доступные конфигурации')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print(f"MMDetection директория: {mmdetection_dir}")
    print("=" * 60)
    
    # Показать доступные конфиги
    if args.list_configs:
        list_available_configs()
        return 0
    
    # Найти или создать конфиг
    config_path = find_config_file(args.config)
    
    if config_path is None:
        if args.create_config:
            config_path = create_default_config()
        else:
            list_available_configs()
            print(f"\n❌ Конфиг не найден: {args.config}")
            print("Используйте --create-config для создания дефолтного конфига")
            print("Или --list-configs для просмотра доступных конфигов")
            return 1
    
    # Загружаем конфиг
    try:
        cfg = Config.fromfile(str(config_path))
        print(f"✅ Конфиг успешно загружен")
    except Exception as e:
        print(f"❌ Ошибка загрузки конфига: {e}")
        return 1
    
    # Обновляем пути к данным
    print(f"\nОбновление конфигурации...")
    
    # Рабочая директория
    cfg.work_dir = args.work_dir
    work_dir_path = Path(cfg.work_dir)
    if not work_dir_path.is_absolute():
        cfg.work_dir = str(mmdetection_dir / cfg.work_dir)
    
    os.makedirs(cfg.work_dir, exist_ok=True)
    print(f"Рабочая директория: {cfg.work_dir}")
    
    # Настройка GPU
    if torch.cuda.is_available() and args.gpu_ids:
        cfg.gpu_ids = args.gpu_ids
        print(f"Используемые GPU: {cfg.gpu_ids}")
    else:
        cfg.gpu_ids = []  # CPU режим
        print("⚠ Режим CPU (CUDA недоступна или gpu-ids не указаны)")
    
    # Настройка seed
    cfg.seed = args.seed
    if args.deterministic:
        cfg.deterministic = True
    print(f"Seed: {cfg.seed}, Детерминированный: {args.deterministic}")
    
    # Настройка возобновления/загрузки
    if args.resume_from:
        cfg.resume = True
        cfg.load_from = args.resume_from
        print(f"Возобновление обучения из: {args.resume_from}")
    elif args.load_from:
        cfg.load_from = args.load_from
        print(f"Загрузка весов из: {args.load_from}")
    elif hasattr(cfg, 'load_from') and cfg.load_from:
        print(f"Загрузка весов из конфига: {cfg.load_from}")
    
    # Сохранение конфигурации
    config_save_path = Path(cfg.work_dir) / "config.py"
    cfg.dump(str(config_save_path))
    print(f"Конфигурация сохранена: {config_save_path}")
    
    # Проверка датасета
    data_root = getattr(cfg, 'data_root', 'datasets/minecraft_fcos')
    dataset_path = Path(data_root)
    if not dataset_path.is_absolute():
        dataset_path = mmdetection_dir / data_root
    
    print(f"\nПроверка датасета: {dataset_path}")
    
    if dataset_path.exists():
        print(f"✅ Датсет найден")
        for split in ['train', 'val', 'test']:
            split_path = dataset_path / split
            if split_path.exists():
                json_files = list(split_path.glob("*.json"))
                img_files = list(split_path.glob("*.jpg")) + list(split_path.glob("*.png"))
                print(f"  {split}: {len(json_files)} аннотаций, {len(img_files)} изображений")
            else:
                print(f"  ⚠ {split}: директория не найдена")
    else:
        print(f"❌ Датсет не найден")
        print(f"Создайте датасет или проверьте путь: {dataset_path}")
        return 1
    
    # Запуск обучения
    print("\n" + "=" * 60)
    print("НАЧАЛО ОБУЧЕНИЯ")
    print("=" * 60)
    
    try:
        runner = Runner.from_cfg(cfg)
        runner.train()
        
        print("\n" + "=" * 60)
        print("✅ ОБУЧЕНИЕ УСПЕШНО ЗАВЕРШЕНО!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n⚠ Обучение прервано пользователем")
        return 130
    except Exception as e:
        print(f"\n❌ Ошибка во время обучения: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())