# configs/fcos/fcos_minecraft.py
_base_ = [
    '../_base_/datasets/coco_detection.py',
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py'
]

# Полная конфигурация модели FCOS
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
        num_classes=17,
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

# Классы Minecraft (17 классов)
classes = [
    'sheep', 'pig', 'cow', 'zombie', 'chicken', 
    'creeper', 'frog', 'skeleton', 'spider', 'fox', 
    'wolf', 'goat', 'enderman', 'turtle', 'bee', 
    'llama', 'ghast'
]

# Метаинформация с палитрой для 17 классов
metainfo = {
    'classes': tuple(classes),
    'palette': [
        (220, 20, 60),    # sheep - красный
        (119, 11, 32),    # pig - бордовый
        (0, 0, 142),      # cow - синий
        (0, 0, 230),      # zombie - голубой
        (106, 0, 228),    # chicken - фиолетовый
        (0, 60, 100),     # creeper - темно-синий
        (0, 80, 100),     # frog - сине-зеленый
        (0, 0, 70),       # skeleton - темно-синий
        (0, 0, 192),      # spider - синий
        (250, 170, 30),   # fox - оранжевый
        (220, 220, 0),    # wolf - желтый
        (170, 170, 170),  # goat - серый
        (152, 251, 152),  # enderman - светло-зеленый
        (107, 142, 35),   # turtle - оливковый
        (70, 130, 180),   # bee - стальной синий
        (128, 64, 128),   # llama - фиолетовый
        (244, 35, 232)    # ghast - розовый
    ]
}

# Уменьшаем размер изображения для ускорения обучения
img_scale = (512, 512)

# Pipeline для тренировки
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]

# Pipeline для тестирования/валидации
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs')
]

# Тренировочный dataloader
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

# Валидационный dataloader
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

# Тестовый dataloader
test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='test/_annotations.voc.json',
        data_prefix=dict(img='test/'),
        test_mode=True,
        pipeline=test_pipeline
    )
)

# Evaluator
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'val/_annotations.voc.json',
    metric='bbox',
    format_only=False,
    backend_args=None,
    classwise=True
)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'test/_annotations.voc.json',
    metric='bbox',
    format_only=False,
    backend_args=None,
    classwise=True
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
        end=1000),
    dict(
        type='MultiStepLR',
        begin=0,
        end=5,
        by_epoch=True,
        milestones=[3, 4],
        gamma=0.1)
]

# Настройки тренировки
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=5,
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
    visualization=dict(type='DetVisualizationHook', draw=False)
)

# Mixed precision - отключаем для надежности
# fp16 = dict(loss_scale='dynamic')

# Настройки окружения
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

# Random seed
randomness = dict(seed=42, deterministic=False)

# Начинаем с нуля
load_from = None

# Рабочая директория
work_dir = './artifacts/fcos'
