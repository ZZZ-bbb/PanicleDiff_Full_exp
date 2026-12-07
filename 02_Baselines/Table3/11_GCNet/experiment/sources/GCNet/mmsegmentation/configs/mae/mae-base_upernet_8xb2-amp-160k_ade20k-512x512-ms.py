_base_ = './mae-base_upernet_8xb2-amp-160k_ade20k-512x512.py'

test_pipeline = [
    dict(type='LoadImageFromFile'),


    dict(type='Resize', scale=(2048, 512), keep_ratio=True),


    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(type='PackSegInputs')
]
val_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))
test_dataloader = val_dataloader
