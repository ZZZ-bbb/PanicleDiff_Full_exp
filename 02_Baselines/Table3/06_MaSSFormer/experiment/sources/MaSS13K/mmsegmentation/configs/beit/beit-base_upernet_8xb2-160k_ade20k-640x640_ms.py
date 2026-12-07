_base_ = './beit-base_upernet_8xb2-160k_ade20k-640x640.py'

test_pipeline = [
    dict(type='LoadImageFromFile'),


    dict(type='Resize', scale=(2560, 640), keep_ratio=True),


    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(type='PackSegInputs'),
]
val_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))
test_dataloader = val_dataloader
