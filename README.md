# cfident-lab

**Nhận diện counterfactual exact cho SCM nhị phân**: khi nào một câu hỏi
"nếu như" (what-if) được xác định duy nhất bởi phân phối quan sát và giả
định nhân quả, và khi không thì khoảng giá trị khả thi *sắc* (sharp) là
bao nhiêu — tính exact bằng quy hoạch tuyến tính trên `Fraction`, kèm
chứng chỉ đối ngẫu kiểm chứng được độc lập.

Lấy cảm hứng từ *Counterfactual Identification under Markov Equivalence*
(Park, Lee, arXiv:2612.36892, nộp 22/12/2026) — thuật toán sound/complete
nhận diện joint counterfactual query từ PAG (lớp tương đương Markov khi có
biến tiềm ẩn gây nhiễu) + phân phối quan sát dương, mở rộng sang query có
điều kiện trên bằng chứng thực tế. **Lab này chỉ đọc abstract**, không tái
lập thuật toán/định nghĩa PAG của tác giả; mô hình dưới đây do lab tự định
nghĩa tường minh để tính cận sắc exact ở quy mô nhỏ.

## Mô hình của lab

- SCM dạng **response-function**: mỗi nút `v` có hàm xác định `f_v` của
  các nút cha; một *type* là một lựa chọn hàm cho mọi nút; `q` là phân
  phối tùy ý trên các type. `q` tùy ý = gây nhiễu tiềm ẩn tùy ý giữa các
  hàm. Ví dụ X→Y có 2×4 = 8 type, biến công cụ Z→X→Y có 32 type.
- Giả định tùy chọn: **đơn điệu** (hàm một cha không phải `(1,0)`) và
  **ngoại sinh của nút gốc** `r` (giá trị của `r` độc lập với mọi hàm còn
  lại). Cho trước `P(r=1)` từ phân phối quan sát, ngoại sinh là các ràng
  buộc **tuyến tính** trên `q`:
  `q(r=0, phần còn lại)/P(r=0) = q(r=1, phần còn lại)/P(r=1)`.
- Phân phối quan sát cố định các ràng buộc đẳng thức tuyến tính trên `q`
  (mỗi ô một ràng buộc). Mọi query counterfactual — kể cả joint
  `P(Y₁=1, Y₀=0)` (PNS), có điều kiện trên bằng chứng thực tế
  `P(Y₀=0 | X=1, Y=1)` (PN), lồng nhau `P(Y_{X_{Z=1}}=1)` — đều tuyến tính
  theo `q` (mẫu số của query có điều kiện là xác suất bằng chứng thực tế,
  đã cố định). Nên cận sắc là LP exact: simplex hai pha Bland trên
  `Fraction`, mỗi cực trị kèm **chứng chỉ đối ngẫu** `y` với `Aᵀy ≥ c`,
  `b·y = cực trị` — kiểm chứng tối ưu độc lập với solver. Oracle liệt kê
  đỉnh (mọi cơ sở) đối chiếu ở mô hình nhỏ.
- Census DAG/lớp tương đương Markov (MEC = skeleton + v-structure) cho
  n = 2, 3, 4 và giá trị `do()` qua phân tích thừa số bị cắt (truncated
  factorisation) khi không có biến tiềm ẩn.

## Phát hiện chính (exact)

- **Gây nhiễu tùy ý: ATE không bao giờ hẹp hơn 1.** Với
  P₀₀=3/10, P₀₁=1/5, P₁₀=1/10, P₁₁=2/5: ATE ∈ [−3/10, 7/10], PNS ∈
  [0, 7/10], PN = PS = [0, 1]. Census toàn bộ phân phối quan sát trên lưới
  mẫu số D = 4/6/8/10 (35/84/165/286 phân phối): độ rộng cận ATE **đúng
  bằng 1 ở mọi phân phối** — dữ liệu quan sát, dù mạnh đến đâu, không thu
  hẹp ATE chút nào nếu gây nhiễu hoàn toàn tự do. Đơn điệu chỉ cắt một
  phía ([0, 7/10], độ rộng trung bình census 0,500) và không đổi cận PNS.
- **Ngoại sinh là ràng buộc tuyến tính, và nó tách ATE khỏi PNS.** X ngoại
  sinh: ATE sụp thành điểm 2/5 nhưng PNS vẫn [2/5, 3/5] (độ rộng trung
  bình census D=10 chỉ 0,081, max 1/2) — hiệu ứng trung bình nhận diện
  được không kéo theo "cần thiết/đủ" cho từng cá thể. Thêm đơn điệu thì
  PNS cũng thành điểm 2/5. PN dưới ngoại sinh [1/2, 3/4] thay vì [0, 1].
- **Biến công cụ: mỗi giả định mua một lượng độ rộng đo được.** ATE thật
  3/10: `q` tùy ý [−3/10, 7/10] (rộng 1) → Z ngoại sinh [−1/10, 3/5]
  (7/10) → thêm đơn điệu [1/10, 3/5] (1/2). Nhưng **hiệu ứng complier
  sụp thành điểm**: tỉ lệ complier 3/10, tử số hiệu ứng 1/10, LATE = 1/3
  đúng tỉ số Wald — trong khi ATE toàn dân vẫn rộng 1/2. Query lồng nhau
  `P(Y_{X_{Z=1}}=1)`: [3/10, 4/5] → điểm 3/5 = P(Y=1|Z=1) khi Z ngoại
  sinh. Quét độ mạnh IV (complier 1/10→1/2, defier cố định 1/10): độ
  rộng cận ATE giảm tuyến tính 19/20 → 3/5, không bao giờ về 0.
- **Cùng một MEC, cùng một phân phối quan sát, ba đáp án.** Census: n=3 có
  25 DAG / 11 MEC (kích thước lớp 1,1,1,1,2,2,2,3,3,3,6); n=4 có 543 DAG
  / 185 MEC, lớp lớn nhất 24, 59 lớp đơn tử. Chuỗi X→Y→Z, fork X←Y→Z,
  chuỗi ngược X←Y←Z cùng một MEC; trên cùng phân phối quan sát sinh từ
  chuỗi (P(Y=X)=4/5, P(Z=Y)=9/10), `P(Z=1|do X=1)` không biến tiềm ẩn là
  **37/50 so 1/2 so 1/2** — MEC một mình không nhận diện nổi hiệu ứng can
  thiệp. Thêm gây nhiễu tùy ý trên từng hình DAG: cận counterfactual
  chuỗi [37/100, 87/100] còn fork/ngược vẫn là điểm 1/2 (can thiệp X
  không chạm được Z theo cấu trúc) — hợp trên MEC rộng 1/2, và độ rộng đó
  đến từ đúng một thành viên của lớp.
- **Hình dạng front-door không tự nhận diện.** X→M→Y với gây nhiễu tiềm ẩn
  X–Y (ATE thật 7/25, công thức front-door cho đúng 7/25 trên mô hình
  sinh): cận ATE với `q` tùy ý là [−3/50, 47/50], rộng đúng 1 — điểm
  front-door nằm trong khoảng nhưng khoảng không sụp, vì độc lập của hàm
  trung gian không phải ràng buộc tuyến tính. Ngược lại giả định "X ngoại
  sinh" bị **chính phân phối quan sát bác bỏ**: LP vô nghiệm. Giả định
  nhận diện có thể kiểm chứng được một phần từ dữ liệu.
- **PN phình vì liên hệ yếu, không vì bằng chứng hiếm.** P(X=Y) giảm
  4/5→1/2: PN dưới ngoại sinh [3/4, 1] → [1/3, 1] → [1/13, 1] → [0, 1].
  Nhưng giữ nguyên xác suất có điều kiện và cho P(X=1) = 1/2, 1/10, 1/100:
  PN giữ nguyên [1/2, 3/4] — độ hiếm của bằng chứng chỉ làm khó *ước
  lượng*, không làm rộng cận nhận diện exact. Bằng chứng xác suất 0 thì
  query có điều kiện không định nghĩa (lab báo lỗi rõ ràng, đúng điều kiện
  dương của abstract).

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 21 test
python3 -m benchmarks.bench                # 8 bảng
```

Chỉ dùng thư viện chuẩn Python.

## English summary

Exact counterfactual identification bounds for binary structural causal
models in response-function form: an arbitrary distribution q over
function types (arbitrary latent confounding), optional monotonicity, and
root exogeneity expressed as linear constraints on q. Every joint /
evidence-conditional / nested counterfactual query is linear in q, so
sharp bounds are exact LPs solved by a Fraction two-phase simplex with
dual optimality certificates, cross-checked by a vertex-enumeration
oracle. Findings: under arbitrary confounding the ATE bound width is
exactly 1 for every observational distribution on the census grids;
exogeneity point-identifies the ATE but not PNS; monotonicity plus
exogeneity point-identifies PNS; an instrument shrinks the ATE width
1 → 7/10 → 1/2 while the complier effect collapses to the Wald point;
one MEC with one observational distribution gives do-values 37/50 vs
1/2 vs 1/2; the front-door shape alone leaves width 1 while a false
exogeneity assumption is refuted by the observational distribution
itself (LP infeasible). Inspired by Park & Lee, arXiv:2612.36892
(abstract only; the PAG algorithm is not reproduced).
