# Grup 1 · Afazi ve beyin MR’ında lezyon analizi

ATLAS v2.0 T1 MR ile nnU-Net segmentasyonu, ARC’ye uyarlama, uzman lezyon haritalarından WAB-R AQ tahmini ve Grad-CAM.

## Atıf ve lisans

Projenin koduna veya sonuçlarına bir çalışmada yer verirken aşağıdaki atıfı kullanın.

> Hikmet Mercan ve Tarsus Üniversitesi EHR-LAB Grup 1. *Afazi ve beyin MR’ında lezyon analizi*. 2026.

- Projenin özgün kodu [MIT Lisansı](LICENSE) ile yayımlanır. Kodu yeniden dağıtırken telif ve lisans bildirimini koruyun.
- Proje ekibinin hak sahibi olduğu özgün rapor metni, görsel katkılar ve bu çalışma kapsamında eğitilen model ağırlıkları [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ile paylaşılır. Yeniden kullanımda atıf verin, lisansı belirtin ve yaptığınız değişiklikleri açıklayın.
- Kaynak veri setleri ve üçüncü taraf bileşenleri kendi sağlayıcılarının kullanım koşullarına tabidir.

## Ortam

Windows, Python 3.11, NVIDIA CUDA GPU ve karşılaştırma için MATLAB R2025b Image Processing Toolbox kullanıldı.

```powershell
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Aşağıdaki değişkenleri veri konumlarına göre ayarlayın. Varsayılan proje kökü bu deponun dizinidir.

```powershell
$env:GRUP1_PROJECT = 'C:\AfaziProjesi'
$env:GRUP1_NNUNET = 'D:\Veriler\nnUNet'
$env:GRUP1_ATLAS_TRAINING = 'D:\Veriler\ATLAS_R2.0\ATLAS_2\Training'
$env:GRUP1_WAB_RESULTS = 'D:\Veriler\ARC_WAB_AQ'
$env:nnUNet_raw = Join-Path $env:GRUP1_NNUNET 'raw'
$env:nnUNet_preprocessed = Join-Path $env:GRUP1_NNUNET 'preprocessed'
$env:nnUNet_results = Join-Path $env:GRUP1_NNUNET 'results'
$env:nnUNet_compile = 'false'
```

## Veri hazırlığı

ATLAS v2.0’ın 655 etiketli vakasını [veri sağlayıcısının erişim koşullarıyla](https://www.nature.com/articles/s41597-022-01401-7) edinin. Aşağıdaki komutlar [ARC ds004884 1.0.2](https://openneuro.org/datasets/ds004884/versions/1.0.2) görüntülerini ve [MNI152NLin2009aSym](https://www.templateflow.org/templates/MNI152NLin2009aSym/) şablonunu hazırlar.

```powershell
python scripts/setup_references.py
python scripts/download_arc_1_0_2.py --download
python scripts/prepare_atlas_nnunet.py
nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres --verify_dataset_integrity -np 4
```

## Segmentasyon

```powershell
foreach ($fold in 0..4) {
    nnUNetv2_train 501 3d_fullres $fold -tr nnUNetTrainer_250epochs -device cuda
    if ($LASTEXITCODE -ne 0) { throw "ATLAS fold başarısız: $fold" }
}
python scripts/evaluate_atlas_hd95.py
python scripts/arc_align_all.py
python scripts/arc_flagged_case_panels.py
python scripts/arc_make_split.py
python scripts/arc_atlas_baseline_prep.py
python scripts/arc_atlas_baseline.py
python scripts/arc_finetune_dataset.py
python scripts/arc_finetune_preprocess.py
python scripts/arc_finetune_train.py
python scripts/arc_finetune_evaluate.py
```

ARC’de 141 eğitim, 31 doğrulama ve 31 bağımsız test hastası kullanıldı. Dış fold’lar için 172 geliştirme hastası kullanılır.

## WAB-AQ, Grad-CAM ve ortak beş fold

```powershell
python scripts/arc_prepare_wab.py
python scripts/arc_wab_train.py
python scripts/arc_wab_scatter.py
python scripts/arc_wab_gradcam.py
python scripts/arc_cv_split.py
python scripts/arc_cv_segmentation.py
python scripts/arc_cv_wab.py
```

İlk ARC uyarlaması 30 epoch, dış-fold deneyleri 12 epoch × 40 güncelleme ile yürütüldü. AQ dış-fold deneyleri aynı 3B DenseNet121 ve klinik girdilerle, fold başına en çok 10 epoch kullanır. Kayıt seçimi iç doğrulama grubundadır.

## MATLAB ve Python ön işleme

ANTsPy’yi aşağıdaki komutla kendi NumPy ve SciPy bağımlılıklarıyla izole bir dizine kurun.

```powershell
python -m pip install --target scripts/antspy_runtime -r requirements-ants.txt
python scripts/setup_references.py --benchmark
$folder = (Resolve-Path -LiteralPath 'scripts/matlab_python_benchmark').Path
$python = (Get-Command python).Source
foreach ($rep in 1..2) {
    python scripts/matlab_python_benchmark/benchmark_full_python.py $rep
    & matlab -batch "p='$folder'; addpath(p); arc_matlab_full(p,'$python',$rep);"
}
python scripts/matlab_python_benchmark/compare_full.py --replicates 2
```

Bu karşılaştırmada sub-M2012 seçildi. SimpleITK N4 ve ANTs SyN iki akışta da aynı ayarlarla çalışır.

## Sonuçlar ve model dosyaları

```powershell
python scripts/delivery_metrics.py
```

Kalite kontrol PDF’si ve sonuç özeti results dizinindedir. Tam checkpoint dosyaları teslimin ayrı arşivlerindedir. Arşivler model ağırlıklarını, eğitim durumunu ve gerekli plan dosyalarını içerir. ZIP içindeki dizinleri yerel nnU-Net results veya GRUP1_WAB_RESULTS klasörüne aktarın.

MR görüntülerini, maskeleri, WAB-AQ kayıtlarını ve erişim bilgilerini veri sağlayıcılarının koşullarına uygun olarak yerel araştırma ortamınızda saklayın.
