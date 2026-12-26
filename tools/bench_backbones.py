"""How fast and how big are candidate backbones? (names, parameters, licence tag from timm)"""
import timm, torch, time
for n in ['mobilenetv3_small_100.lamb_in1k','mobilenetv4_conv_small.e2400_r224_in1k','mobilenetv3_large_100.ra_in1k','mobilenetv4_conv_medium.e500_r224_in1k','efficientnet_lite0.ra_in1k','repvit_m0_9.dist_450e_in1k','vit_small_patch14_dinov2.lvd142m']:
    try:
        kw = dict(img_size=224) if 'vit_small' in n else {}
        m = timm.create_model(n, pretrained=True, **kw).eval()
        x = torch.randn(1,3,224,224); torch.set_num_threads(1)
        with torch.no_grad():
            m(x); t=time.time(); [m(x) for _ in range(5)]
        print(n, round(sum(p.numel() for p in m.parameters())/1e6,2),'M', round((time.time()-t)/5*1000),'ms', m.num_features, m.pretrained_cfg.get('license'), m.pretrained_cfg.get('hf_hub_id'), flush=True)
    except Exception as e: print(n, 'ERR', str(e)[:200])
