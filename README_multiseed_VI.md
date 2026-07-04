# Chạy multi-seed cho bài Full-FIS

Mục tiêu là thay các bảng point estimate bằng bảng `mean±std` trên nhiều seed. Đặt hai file sau vào thư mục code gốc `fullfis_v2`:

- `run_multiseed_fullfis.sh`
- `aggregate_multiseed_results.py`

Sau đó chạy:

```bash
SEEDS="1234 2026 3407" EPOCHS=100 bash run_multiseed_fullfis.sh
```

Kết quả cuối nằm ở:

```text
multiseed_fullfis/canonical_multiseed/
```

Các file dùng cho bài báo:

- `multiseed_summary.csv`: nguồn dữ liệu chính.
- `table_psnr_mean_std.tex`: bảng PSNR `mean±std`.
- `table_ssim_mean_std.tex`: bảng SSIM `mean±std`.
- `table_gain_psnr_mean_std.tex`: bảng gain PSNR so với baseline.
- `multiseed_validation_report.txt`: kiểm tra số seed.

Bản này bỏ `full_k` khỏi bảng chính vì bài hiện chốt theo hướng Full-FIS chắc chắn.
