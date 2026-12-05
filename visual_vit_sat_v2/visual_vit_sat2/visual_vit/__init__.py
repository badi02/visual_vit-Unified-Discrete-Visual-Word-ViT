"""visual_vit: unified visual-word tokenisation for Vision Transformers (built on lucidrains/vit-pytorch).

Light on purpose (no torch import here). Use the submodules:
    config       CFG, init_runtime, RT, SOURCE / EXTERNALS (+ class maps)
    data         describe_inputs, get_data
    codebooks    kmeans(++), pso / gwo / aco (bio-inspired codebooks), quality()
    tokenizers   unified interface: VWTokenizer (pixel/hog/stats/color/hybrid/sift/sift_color x kmeans/pso/gwo/aco), VQTokenizer, DVAETokenizer
    models       VisualViT/VWNet, PixelViT, VQViT (end-to-end), SharedVocabViT (visual+text vocabulary), build_model
    engine       Runner (resumable experiments -> results.csv)
    pretrain     masked-visual-word modelling (MVWM) and masked-pixel baseline, checkpoints reused by Runner.run(init_from=...)
    experiments  stages(), ssl_plan(), pick_best()
    analysis     summarize, compare, vs_reference, codebook_table, plot_lowdata, show_codebook
    interpret    attention rollout, occlusion importance, top words per class, text-token alignment
"""
__version__ = "0.2.0"
