# Audit và quyết định tương thích

## Giao diện sản phẩm ngày 2026-11-21

| Phát hiện trên giao diện trước đó | Thay đổi |
| --- | --- |
| Trang Modal mở thẳng vào Gradio. Công cụ nghiên cứu nằm cạnh truy vấn thường ngày. | `app/product_ui.py` phục vụ workspace ở `/ui/`. Dùng `/ui/?view=lab` cho giao diện Gradio và các công cụ nghiên cứu. |
| Người dùng phải điền nhiều trường trước khi thấy ví dụ và khó biết đang chờ tải ảnh hay chờ inference. | `app/product/index.html` đặt ví dụ có ảnh thật cạnh form và hiển thị tiến độ tải tệp, trạng thái inference, lỗi từng trường và lỗi từ API. |
| Trình xem chỉ hiển thị một ảnh; việc đổi đầu vào dễ làm mất ngữ cảnh của kết quả. | `app/product/assets/product.js` giữ ảnh tham chiếu và bộ sưu tập của mỗi truy vấn, mở đối chiếu hai ảnh, báo khi đầu vào đã đổi và lưu 6 truy vấn trong bộ nhớ của trang hiện tại. |
| Các lượt lấy ảnh qua Gradio cần cache riêng và có thể trễ khi lấy nhiều ảnh. | Workspace dùng trực tiếp URL ảnh có phiên bản của REST API. Chỉ hiển thị ảnh thuộc đúng lần xếp hạng. |

Các endpoint REST và Gradio SDK dùng cùng FastAPI app. Modal đóng gói workspace từ
thư mục `app/` hiện có và phục vụ HTTPS qua entrypoint cũ.
Kiểm tra theo [Vercel Web Interface Guidelines](https://raw.githubusercontent.com/vercel-labs/web-interface-guidelines/main/command.md).

Chrome kiểm thử từ 320 đến 1.440 px trên local và trên preview HTTPS dùng Tesla T4.
Ví dụ Fashion-IQ trong gallery `shirt` đầy đủ trả `B00822FD2I` ở hạng 1.
Cùng một ảnh chó, hai mô tả khác nhau trả hai ảnh hạng 1 khác nhau. Cả ba lượt
trả đủ 3 ảnh đúng phiên bản gallery. Kiểm thử cũng xác nhận kéo thả, chọn tệp trên
mobile, phục hồi sau lỗi 422, xem đối chiếu, phím điều hướng, lịch sử phiên và
đường dẫn Gradio lab. Pytest có 50 ca đạt và 4 ca opt-in được bỏ qua.

## Audit giao diện ngày 2026-11-20

| Phát hiện | Thay đổi |
| --- | --- |
| Gallery truyền một danh sách cột vào cấu hình Gradio. DOM nhận giá trị CSS `2,3,4`, làm bố cục lưới thiếu ổn định. | `app/workspace.css` đặt lưới 3 cột trên màn hình rộng và 2 cột trên màn hình nhỏ. Mỗi thẻ hiện hạng, điểm và ID. |
| Ảnh lớn dùng trình xem mặc định, có nút lồng nhau trong DOM và thiếu vị trí focus sau khi đóng. | `app/workspace.js` mở hộp thoại từ thẻ ảnh, hỗ trợ các phím mũi tên, Esc và trả focus về thẻ đã mở. |
| Trạng thái kết nối dùng chung với trạng thái truy vấn. Lỗi đầu vào khó gắn với trường cần sửa. | `app/gradio_app.py` tách trạng thái dịch vụ, tiến trình, kết quả rỗng và lỗi. Trường nhập không hợp lệ nhận focus và thông báo dành cho trình đọc màn hình. |
| Trên Windows, tải lại cùng tệp có thể khiến Gradio ghi đè cache khi Chrome đang đọc preview. | Dùng lại bản cache theo hash và ghi bản thay thế qua tệp tạm để tránh trả ảnh đang ghi dở. |
| Giao diện tải URL ảnh tuần tự. Một ảnh hỏng làm mất cả bộ kết quả. | Callback tải song song có giới hạn, đối chiếu gallery và phiên bản xếp hạng trước khi lấy ảnh, giữ hạng gốc khi một ảnh thiếu. |
| Danh sách mẫu phụ thuộc báo cáo Fashion-IQ tại máy chạy. | Giao diện cung cấp ví dụ Fashion-IQ và CIRR khi có đúng gallery. Ảnh tham chiếu được lấy từ snapshot đã chọn, cùng với caption và gallery của ví dụ. |

Kiểm tra theo [Vercel Web Interface Guidelines](https://raw.githubusercontent.com/vercel-labs/web-interface-guidelines/main/command.md).
Gallery mẫu CIRR dùng 4 ảnh đối chiếu với hash ảnh dev trong [metadata NLVR2](https://github.com/lil-lab/nlvr/tree/master/nlvr2).
Cách dựng gallery và chạy ví dụ nằm trong [README](../README.md#chạy-nhanh-trên-windows).

Chrome đã chạy luồng chọn tệp, kéo thả, tải lặp, đổi gallery, xem ảnh và kiểm tra
focus ở các kích thước từ 320 đến 1.440 px. KEDs BEST trả `B000N9FHLU` Top-1
cho ví dụ sơ mi xanh và `dev-105-1-img1` Top-1 cho ví dụ CIRR. Hai ca này chạy
trên các bộ ảnh mẫu. Pytest chạy 49 ca thành công, 4 ca dùng cờ artifacts được bỏ qua.

Xem [audit demo 2026-11-18](demo_audit.md) để biết BEST hiện dùng, kết quả kiểm thử và
phạm vi đối chiếu Notebook 19D. Các mục bên dưới ghi lại audit lịch sử của bản cũ.

Đối chiếu ngày 2026-11-17; giữ nguyên `plan.md` và toàn bộ file/tài nguyên ban đầu.

## Inventory

Repository ban đầu có README 6 bytes và kế hoạch. Không tìm thấy notebook/checkpoint
trong repository hoặc các thư mục dự án lân cận được kiểm tra. `../keds_production`
có CLIP wrapper, knowledge retrieval và một kiến trúc MHA/GELU/LayerNorm ba token,
nhưng Phi-A ở đó dùng pretrained SEARLE. Không nhập kiến trúc này vào family v21.
`../data` có contact sheets và bảng câu hỏi; không dùng chúng làm benchmark hay
coi contact sheet là ảnh gốc của gallery.

## Nguồn đã đối chiếu

- [KEDs paper](https://arxiv.org/html/2403.16005v1), §§3.2–3.4, 4.1–4.2.
- [Official code](https://github.com/suoych/KEDs/tree/dfe214015f68d731871a4db5e8f3b5d05680b268),
  `src/model/model.py`, `src/eval_utils.py`, `src/data.py`, `src/eval_retrieval.py`, `src/trainer.py`.
- [Source artifacts](https://huggingface.co/nightfurry/keds-500k-training-resume/tree/f14b9e3568e8e57fe522c7cf3397dc973840d632).
- [v21 artifacts](https://huggingface.co/nightfurry/keds-500k-resume-training-v21/tree/42dcde4c9b437e1eac8978c7bed9de117178b12b).
- [Fashion-IQ](https://github.com/XiaoxiaoGuo/fashion-iq/tree/f71b16c3b09ef03b02c0fed160fa072fb3b8aa16).
- [CIRR dataset branch](https://github.com/Cuberick-Orion/CIRR/tree/2276fba2d2c53862c8ae79ea18e1f1ae03719f56),
  [submission documentation](https://github.com/Cuberick-Orion/CIRR/blob/5cfd587f247c6d287900fcc4c6b3fdf81f7dab4d/Test-split_server.md).

Các revision/hash đầy đủ của file tải về nằm trong
`reports/artifact_download_manifest.json`; token không nằm trong report.

## Kiến trúc được chọn

| Thuộc tính | Quyết định và bằng chứng |
|---|---|
| CLIP | HF `openai/clip-vit-large-patch14`, revision `32bd64288804d66eefd0ccbe215aa642df71cc41`, 768 chiều |
| MLP | IM2TEXT 768→512→512→768, ReLU, dropout 0.1; keys/shapes strict-match v21 |
| Cross-attention | Hai CrossFormer độc lập, mỗi cái 3 lớp, 8 heads × 64; không thêm residual/LayerNorm |
| Token order | visual knowledge, text knowledge, mapped reference: theo official forward, không đổi theo thứ tự minh họa paper |
| Neighbor retrieval | Image→image và image→text Top-K độc lập, K=16; theo official code |
| Reference feature | L2-normalized: DB train features đã unit norm, dùng cấu hình này cho v21 |
| Composition | `a photo of * , {modification}`; thay marker bằng 3 tokens và dịch EOT thêm 2 |
| Fusion | Chuẩn hóa mỗi stream, alpha-weighted sum rồi L2-normalize |
| Matching | Exact cosine qua FAISS IndexFlatIP, knowledge và target gallery độc lập |

Các quy tắc normalization/prompt đã chạy được bằng checkpoint thật nhưng **chưa
được so output với notebook KEDs21_30ep.ipynb**, vì notebook không có trong các kho
artifact. Numerical parity của BKP đã so với ba class official. Chưa kết luận
toàn bộ inference parity với notebook hay OpenAI-native CLIP.

## Checkpoint và metric

BEST exports có ba module dict và meta branch/architecture; không tự chứa epoch.
LAST có `state_dict`, `optimizer`, `epoch`, `losses`, `phase`, `meta`.
Hai LAST có epoch=8, khớp báo cáo 9 completed epochs. Optimizer AdamW load được
và các momentum tensors đúng shape/hữu hạn. Không có scheduler/global-step/RNG.
Vì vậy không gọi lần tiếp tục từ LAST cũ là exact resume.

Theo remote `best_metrics.json`, BEST Phi-M là epoch 9, Phi-A epoch 7, được chọn
trên Fashion-IQ DEVELOPMENT subset. Không tái xuất các số này thành benchmark
đã chạy local. Source preflight tự xác định `exact_paper_reproduction=false`,
với các khác biệt HF CLIP, pseudo-triplets, training trên DB rows, scheduler
và self-exclusion. Tên mode giữ `author_style_approximation`.

## Sửa lỗi theo tài nguyên thật

1. FAISS monolithic build tăng capacity và gây `std::bad_alloc`. Giữ nguyên file
   partial 1.536 GB cho audit; dùng các shard IndexFlatIP 16.384 rows. Hợp nhất
   exact Top-K hai modalities độc lập; unit test so với brute-force cosine.
2. Windows PyTorch dùng Intel OpenMP còn FAISS wheel dùng LLVM OpenMP, gây
   `OMP Error #15` và abort khi search. FAISS chạy trong subprocess riêng trên
   Windows; Linux dùng native backend. Không dùng `KMP_DUPLICATE_LIB_OK`.
3. Một integration run bị native access violation khi safetensors đang load
   trong lúc downloader chạy lại trên cùng weights. Chưa chứng minh duy nhất
   nguyên nhân native crash; đã bỏ thao tác download trên file LFS có SHA đúng,
   chạy validation/download trước serving, và integration chạy lại thành công.
4. Gradio SDK coi key `path` trong model inspector là một file download. Đã bỏ
   filesystem path khỏi model-info public; vẫn giữ hashes/metadata trong report.

## Benchmark protocol

Fashion-IQ val có dress 2.017 queries/3.817 images, shirt 2.038/6.346,
toptee 1.961/5.373. Dùng caption2 `and` caption1 như official KEDs, giữ full
category gallery; macro average ba categories. CIRR val có 4.181 queries/2.297
images, test1 4.148/2.315. CIRR bỏ reference bằng ID, tính global R@1/5/10/50 và
subset R@1/2/3. Test1 chỉ xuất submission `recall`/`recall_subset`, không tính
metric khi không có labels. Các số lượng trên là audit annotations, không phải
kết quả model. Chưa có raw benchmark images local để chạy full evaluation.

