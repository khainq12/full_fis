# V3 K-sweep patch: xử lý nhận xét về bão hòa `los_rel`

Bản vá này giữ `Full-FIS` là phương pháp chính. Không lấy `full_k` làm contribution chính.
Mục tiêu là kiểm tra đúng hơn tác động của Rician K-factor, vì `los_rel=K/(K+1)` bão hòa nhanh: K=4 cho `los_rel=0.8`, K=10 cho `los_rel=0.909`, nên khác biệt PSNR giữa hai mức này có thể nhỏ.

## Thay đổi chính

1. `channel.py` xuất thêm descriptor không chỉ dựa vào `K/(K+1)`:
   - `los_amp_rel = sqrt(K/(K+1))`
   - `nlos_amp_rel = sqrt(1/(K+1))`
   - `rician_k_db_norm`
   - `rician_k_log_norm`

2. `run_clean_rician_k.sh` mặc định đánh giá K dày hơn:

```bash
EVAL_K_LIST="0 0.25 0.5 1 2 4 10"
```

Train mặc định vẫn giữ:

```bash
TRAIN_K_LIST="0 1 4 10"
```

để kết quả vẫn so sánh được với bản v3 trước. Có thể train dày hơn bằng:

```bash
TRAIN_K_LIST="0 0.5 1 2 4 10" EVAL_K_LIST="0 0.25 0.5 1 2 4 10" bash run_clean_rician_k.sh
```

3. `run_v3_k_sweep_eval_only.sh` cho phép đánh giá lại K dày hơn từ checkpoint đã có, không cần train lại.

4. `make_k_sweep_tables.py` sinh bảng descriptor và bảng gain theo K.

## Chạy nhanh nếu đã có checkpoint v3

```bash
bash run_v3_k_sweep_eval_only.sh
```

Kết quả chính:

```text
canonical_v3_k_sweep/canonical_results.csv
k_sweep_tables_v3/table_k_descriptor_map.tex
k_sweep_tables_v3/table_full_gain_vs_k.tex
k_sweep_tables_v3/k_sweep_report.txt
```

## Chạy lại đầy đủ

```bash
SEED=1234 EPOCHS=100 bash run_clean_rician_k.sh
```

Nếu chạy journal nên dùng multi-seed ngoài script này, ví dụ `SEEDS="1234 2026 3407"` với wrapper multi-seed đã có.

## Cách diễn giải

Nếu gain theo K thay đổi rất nhỏ, không coi đó là lỗi. Kết luận đúng là: dưới chuẩn hóa công suất trung bình, ảnh hưởng của SNR và spatial power allocation lớn hơn fine-grained K variation trong vùng LoS-dominant. Khi K=4 và K=10 đã đều gần bão hòa theo `K/(K+1)`, PSNR sát nhau là hợp lý.
