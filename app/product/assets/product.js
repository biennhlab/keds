"use strict";

const byId = id => document.getElementById(id);
const settings = JSON.parse(byId("product-settings").textContent);
const form = byId("query");
const fields = byId("query-fields");
const fileInput = byId("reference");
const modification = byId("modification");
const gallerySelect = byId("gallery");
const topK = byId("top-k");
const search = byId("search");
const dropArea = byId("drop-area");
const feedback = byId("feedback");
const dialog = byId("image-dialog");
const historyDialog = byId("history-dialog");
const collect = new Map();
const history = [];
const photoUrls = new Set();
const formats = new Set(["image/jpeg", "image/png", "image/webp", "image/bmp", "image/x-ms-bmp"]);
const numbers = new Intl.NumberFormat("vi");
const similarity = new Intl.NumberFormat("vi", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const times = new Intl.DateTimeFormat("vi", { hour: "2-digit", minute: "2-digit" });
const methods = [
    { profile: "E0", label: "Truy xuất thông thường", grid: "result-grid", meta: "e0-meta", empty: "e0-empty" },
    { profile: settings.comparison.profile, label: "P4 Gallery Rerank", grid: "p4-result-grid", meta: "p4-meta", empty: "p4-empty" },
];
const galleryNames = {
    dress: "Fashion-IQ · Đầm", shirt: "Fashion-IQ · Sơ mi", toptee: "Fashion-IQ · Áo",
    cirr: "CIRR · Validation", "cirr-demo": "CIRR · Bộ ảnh mẫu",
    "cirr-train": "CIRR · Train", "cirr-test1": "CIRR · Test",
    "fashion-demo-dress-32": "Fashion-IQ · Đầm (mẫu)",
    "fashion-demo-shirt-32": "Fashion-IQ · Sơ mi (mẫu)",
    "fashion-demo-toptee-32": "Fashion-IQ · Áo (mẫu)",
};

let reference;
let active;
let busy = false;
let checking = false;
let selection = 0;
let viewIndex = 0;
let viewBranch;
let viewTrigger;

function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
}

function imagePath(gallery, image, version) {
    return "/api/v1/gallery/" + encodeURIComponent(gallery) + "/images/" + encodeURIComponent(image)
        + "?version=" + encodeURIComponent(version);
}

function galleryName(id) {
    return Object.hasOwn(galleryNames, id) ? galleryNames[id] : id;
}

function setBusy(value) {
    busy = value;
    fields.disabled = value;
    byId("open-history").disabled = value;
    byId("jump-examples").disabled = value;
    byId("refresh").disabled = value || checking;
    byId("example-grid").inert = value;
    byId("comparison-example-grid").inert = value;
}

function showFeedback(message, type = "info") {
    feedback.hidden = !message;
    feedback.dataset.type = type;
    feedback.setAttribute("role", type === "error" ? "alert" : "status");
    feedback.textContent = message;
}

function setFieldError(id, control, message = "") {
    const error = byId(id);
    error.textContent = message;
    error.hidden = !message;
    if (message) {
        control.setAttribute("aria-invalid", "true");
        control.setAttribute("aria-errormessage", id);
    } else {
        control.removeAttribute("aria-invalid");
        control.removeAttribute("aria-errormessage");
    }
}

function updateFormStatus() {
    byId("text-count").textContent = numbers.format(modification.value.length) + " / " + settings.maxTextLength;
    byId("stale-query").hidden = !active || (
        active.reference === reference && active.text === modification.value.trim() &&
        active.gallery === gallerySelect.value && active.topK === topK.valueAsNumber
    );
}

function freeUnusedPhotos() {
    const used = new Set(history.map(snapshot => snapshot.reference.url));
    if (reference) used.add(reference.url);
    if (active) used.add(active.reference.url);
    for (const url of photoUrls) {
        if (used.has(url)) continue;
        URL.revokeObjectURL(url);
        photoUrls.delete(url);
    }
}

function setReference(photo) {
    reference = photo;
    byId("pick-file").hidden = Boolean(photo);
    byId("preview").hidden = !photo;
    byId("file-name").hidden = !photo;
    const image = byId("reference-image");
    if (photo) {
        image.src = photo.url;
        byId("file-name").textContent = photo.file.name;
    } else {
        image.removeAttribute("src");
        fileInput.value = "";
    }
    setFieldError("file-error", byId("pick-file"));
    setFieldError("file-error", byId("replace-file"));
    freeUnusedPhotos();
    updateFormStatus();
}

async function previewFile(file, source = {}) {
    if (!formats.has(file.type) && !/\.(?:jpe?g|png|webp|bmp)$/i.test(file.name)) {
        throw new Error("Chọn tệp JPEG, PNG, WebP hoặc BMP.");
    }
    if (file.size > settings.maxUploadMb * 1024 ** 2) {
        throw new Error("Chọn ảnh tối đa " + settings.maxUploadMb + " MB.");
    }

    const url = URL.createObjectURL(file);
    const image = new Image();
    image.src = url;
    try {
        await image.decode();
        if (image.naturalWidth * image.naturalHeight > settings.maxPixels) {
            throw new Error("Hãy giảm kích thước ảnh xuống dưới " + numbers.format(settings.maxPixels) + " pixel.");
        }
    } catch (error) {
        URL.revokeObjectURL(url);
        if (error instanceof DOMException) throw new Error("Không đọc được ảnh. Hãy thử một tệp khác.");
        throw error;
    }
    photoUrls.add(url);
    return { file, url, ...source };
}

async function chooseFile(file) {
    if (!file || busy) return;
    const attempt = ++selection;
    search.disabled = true;
    try {
        const photo = await previewFile(file);
        if (attempt === selection) {
            setReference(photo);
            showFeedback("");
        } else {
            freeUnusedPhotos();
        }
    } catch (error) {
        if (attempt === selection) {
            const control = reference ? byId("replace-file") : byId("pick-file");
            setFieldError("file-error", control, error.message);
            control.focus();
        }
    } finally {
        if (attempt === selection) search.disabled = false;
        fileInput.value = "";
    }
}

function populateGalleries(galleries, selected = gallerySelect.value) {
    collect.clear();
    gallerySelect.replaceChildren();
    for (const entry of galleries) {
        if (entry.gallery_id === "demo") continue;
        collect.set(entry.gallery_id, entry);
        gallerySelect.add(new Option(
            galleryName(entry.gallery_id).replace(/^Fashion-IQ · /, "") + " · " + numbers.format(entry.count),
            entry.gallery_id
        ));
    }
    if (collect.size === 0) gallerySelect.add(new Option("Chưa có bộ sưu tập", ""));
    const first = ["dress", "fashion-demo-dress-32", "shirt"].find(id => collect.has(id));
    gallerySelect.value = collect.has(selected) ? selected : first || gallerySelect.options[0].value;
}

function buildExamples() {
    const comparisons = settings.comparison.examples.filter(preset => collect.has(preset.gallery_id));
    renderExamples(byId("comparison-example-grid"), comparisons);
    byId("comparison-examples").hidden = !comparisons.length;

    const available = settings.examples.filter(example => collect.has(example.gallery_id));
    const cirrGallery = collect.has("cirr") ? "cirr" : "cirr-demo";
    const selected = available.filter(preset => preset.gallery_id === cirrGallery);
    const fashion = new Map();
    for (const preset of available) {
        if (preset.gallery_id === "demo" || preset.gallery_id === "cirr" || preset.gallery_id === "cirr-demo") continue;
        const family = preset.gallery_id.replace(/^fashion-demo-/, "").replace(/-32$/, "");
        if (!fashion.has(family)) fashion.set(family, preset);
        if (fashion.size >= 3) break;
    }
    const otherPresets = [...selected, ...fashion.values()];
    renderExamples(byId("example-grid"), otherPresets);
    byId("examples").hidden = !otherPresets.length;
    byId("jump-examples").hidden = !comparisons.length && !otherPresets.length;
}

function renderExamples(examples, presets) {
    examples.replaceChildren();
    for (const preset of presets) {
        const entry = collect.get(preset.gallery_id);
        const item = node("button", "example-card");
        item.type = "button";
        const photo = node("img");
        photo.alt = "";
        photo.width = 220;
        photo.height = 125;
        photo.loading = "lazy";
        photo.src = imagePath(preset.gallery_id, preset.reference_id, entry.version);
        photo.addEventListener("error", () => {
            photo.hidden = true;
            item.classList.add("image-unavailable");
        });
        const copy = node("span", "example-copy");
        const label = preset.title || galleryName(preset.gallery_id);
        const caption = node("span", "example-caption", preset.modification);
        caption.lang = "en";
        copy.append(node("strong", "", label), caption);
        item.append(photo, copy);
        item.addEventListener("click", () => loadExample(preset));
        examples.append(item);
    }
}

async function refresh() {
    if (checking || busy) return;
    checking = true;
    const connection = byId("connection");
    connection.dataset.state = "waiting";
    connection.textContent = "Đang kết nối…";
    byId("refresh").disabled = true;
    try {
        const options = { cache: "no-store", signal: AbortSignal.timeout(120000) };
        const [ready, listing] = await Promise.all([
            fetch("/ready", options), fetch("/api/v1/gallery", options),
        ]);
        if (!listing.ok) throw new Error();
        populateGalleries(await listing.json());
        buildExamples();
        const searchable = ready.ok && collect.size > 0;
        connection.dataset.state = searchable ? "ready" : "unavailable";
        connection.textContent = searchable ? "Sẵn sàng tìm kiếm" : collect.size ? "Đang chờ model" : "Chưa có bộ sưu tập";
    } catch {
        connection.dataset.state = "unavailable";
        connection.textContent = "Chưa kết nối được";
    } finally {
        checking = false;
        byId("refresh").hidden = false;
        byId("refresh").disabled = busy;
        updateFormStatus();
    }
}

async function loadExample(preset) {
    if (busy) return;
    const entry = collect.get(preset.gallery_id);
    if (!entry) return;
    ++selection;
    search.disabled = false;
    setBusy(true);
    showFeedback("Đang tải ảnh tham chiếu của ví dụ…");
    let loaded = false;
    try {
        const response = await fetch(imagePath(preset.gallery_id, preset.reference_id, entry.version),
            { signal: AbortSignal.timeout(30000) });
        if (!response.ok) throw new Error();
        const blob = await response.blob();
        const file = new File([blob], preset.reference_id + ".png", { type: blob.type });
        setReference(await previewFile(file, { id: preset.reference_id, gallery: preset.gallery_id, preset }));
        modification.value = preset.modification;
        gallerySelect.value = preset.gallery_id;
        if (preset.target_id) topK.value = Math.min(5, settings.maxTopK);
        setFieldError("text-error", modification);
        setFieldError("gallery-error", gallerySelect);
        updateFormStatus();
        showFeedback("Đã nạp ví dụ. Bấm Tìm ảnh để xem kết quả.");
        loaded = true;
    } catch {
        showFeedback("Chưa tải được ví dụ này. Hãy làm mới bộ sưu tập hoặc thử ví dụ khác.", "error");
    } finally {
        setBusy(false);
        if (loaded) modification.focus();
    }
}

function checkForm() {
    const referenceControl = reference ? byId("replace-file") : byId("pick-file");
    const validations = [
        ["file-error", referenceControl, reference ? "" : "Chọn ảnh tham chiếu hoặc dùng một ví dụ."],
        ["text-error", modification, modification.value.trim() ? "" : "Nhập mô tả thay đổi bằng tiếng Anh."],
        ["gallery-error", gallerySelect, collect.has(gallerySelect.value) ? "" : "Chọn hoặc làm mới bộ sưu tập."],
        ["top-k-error", topK, topK.validity.valid && Number.isInteger(topK.valueAsNumber) ? "" :
            "Nhập số từ 1 đến " + settings.maxTopK + "."],
    ];
    for (const [error, control, message] of validations) setFieldError(error, control, message);
    const invalid = validations.find(([, , message]) => message);
    if (invalid) {
        showFeedback("Kiểm tra các trường được đánh dấu rồi thử lại.", "error");
        invalid[1].focus();
    }
    return !invalid;
}

function phase(title, detail, progress) {
    byId("phase-title").textContent = title;
    byId("phase-detail").textContent = detail;
    const bar = byId("transfer-progress");
    bar.hidden = progress === undefined;
    if (progress !== undefined) bar.value = progress;
}

function postSearch(data, trackUpload) {
    return new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.open("POST", "/api/v1/search");
        request.responseType = "json";
        request.timeout = 180000;
        if (trackUpload) {
            request.upload.addEventListener("progress", event => {
                if (event.lengthComputable) phase("Đang tải ảnh lên…", "Đang gửi ảnh tham chiếu.", event.loaded * 100 / event.total);
            });
            request.upload.addEventListener("load", () => {
                phase("Đang tìm ảnh…", "Đang xếp hạng ảnh bằng hai phương pháp.");
            });
        }
        request.addEventListener("load", () => {
            if (request.status === 200 && request.response) {
                resolve(request.response);
                return;
            }
            const messages = {
                404: "Bộ sưu tập đã thay đổi. Hãy làm mới danh sách và thử lại.",
                413: "Ảnh vượt giới hạn dung lượng hoặc kích thước. Hãy chọn ảnh nhỏ hơn.",
                422: "Ảnh hoặc mô tả chưa hợp lệ. Hãy thử ảnh khác hoặc rút ngắn mô tả.",
                503: "Dịch vụ đang khởi động. Đợi một lát rồi bấm Tìm ảnh lại.",
            };
            const id = request.getResponseHeader("x-request-id");
            reject(new Error((messages[request.status] || "Chưa tìm được ảnh. Hãy thử lại.") +
                (id ? " Mã yêu cầu " + id + "." : "")));
        });
        request.addEventListener("error", () => reject(new Error("Mất kết nối trong khi tìm ảnh. Hãy thử lại.")));
        request.addEventListener("timeout", () => reject(new Error("Tìm kiếm quá thời gian chờ. Hãy thử lại.")));
        request.send(data);
    });
}

function setStage(stage) {
    byId("empty-results").hidden = stage !== "empty";
    byId("progress-view").hidden = stage !== "loading";
    byId("result-content").hidden = stage !== "results";
    byId("result-count").hidden = stage !== "results";
}

function scoreLabel(row) {
    const label = (row.score_type || "cosine").startsWith("cosine") ? "Cosine" : "Relevance";
    return label + " " + similarity.format(row.score);
}

function renderResults(snapshot) {
    active = snapshot;
    const hasResults = snapshot.branches.some(branch => branch.rows.length);
    const omitted = snapshot.branches.some(branch => branch.omitted);
    setStage(hasResults ? "results" : "empty");
    if (!hasResults) {
        showFeedback(omitted ? "Chưa tải được ảnh từ phiên bản bộ sưu tập đã xếp hạng. Hãy thử tìm lại." :
            "Không có ảnh để trả về. Hãy chọn bộ sưu tập có thêm ảnh hoặc đổi ảnh tham chiếu.",
        omitted ? "error" : "info");
        return;
    }
    byId("result-count").textContent = resultCounts(snapshot);
    byId("summary-image").src = snapshot.reference.url;
    byId("summary-gallery").textContent = galleryName(snapshot.gallery);
    byId("summary-text").textContent = snapshot.text;
    renderTarget(snapshot);
    for (const branch of snapshot.branches) renderBranch(branch, snapshot.targetId);
    showFeedback(omitted ? "Một số ảnh bị bỏ qua vì phiên bản bộ sưu tập không khớp." : "");
    updateFormStatus();
}

function resultCounts(snapshot) {
    return snapshot.branches.map(branch => numbers.format(branch.rows.length)).join(" + ") + " ảnh";
}

function renderTarget(snapshot) {
    byId("target-summary").hidden = !snapshot.targetId;
    if (!snapshot.targetId) return;
    byId("target-image").src = imagePath(snapshot.gallery, snapshot.targetId, snapshot.galleryVersion);
    const ranks = snapshot.branches.map(branch => branch.rows.find(row => row.image_id === snapshot.targetId)?.rank);
    const [baseline, p4] = ranks.map(rank => rank ?? Infinity);
    const topLabel = "Top " + numbers.format(snapshot.topK);
    const rankText = rank => rank ? "hạng " + numbers.format(rank) : "ngoài " + topLabel;
    let outcome = "Cùng thứ hạng.";
    if (!ranks.some(Boolean)) outcome = "Cả hai nhánh đều nằm ngoài " + topLabel + ".";
    else if (baseline < p4) outcome = "Truy xuất thông thường xếp ảnh đích cao hơn.";
    else if (p4 < baseline) outcome = "P4 Gallery Rerank xếp ảnh đích cao hơn.";
    byId("target-outcome").textContent = "E0 " + rankText(ranks[0]) + " · P4 " + rankText(ranks[1]) + ". " + outcome;
}

function renderBranch(branch, targetId) {
    const grid = byId(branch.grid);
    grid.replaceChildren();
    byId(branch.meta).textContent = branch.profile + " · " + numbers.format(Math.round(branch.latency)) + " ms";
    byId(branch.empty).hidden = Boolean(branch.rows.length);
    branch.rows.forEach((row, index) => {
        const isTarget = row.image_id === targetId;
        const item = node("li", "result-card");
        const button = node("button", "result-button");
        button.type = "button";
        button.setAttribute("aria-haspopup", "dialog");
        button.setAttribute("aria-label", branch.label + ", hạng " + row.rank + ", " +
            scoreLabel(row) + (isTarget ? ", ảnh đích" : ""));
        const surface = node("span", "result-thumb");
        const image = node("img");
        image.alt = "Ảnh kết quả hạng " + row.rank;
        image.width = 280;
        image.height = 220;
        image.loading = index < 3 ? "eager" : "lazy";
        image.src = row.image_url;
        const label = node("span", "image-message", "Ảnh tạm thời không khả dụng");
        label.hidden = true;
        image.addEventListener("error", () => {
            image.hidden = true;
            label.hidden = false;
        });
        surface.append(image, label, node("span", "rank", "#" + row.rank));
        const meta = node("span", "result-meta");
        meta.append(node("strong", "", scoreLabel(row)), node("span", "image-id", row.image_id));
        if (isTarget) meta.append(node("span", "result-target", "Ảnh đích"));
        button.append(surface, meta);
        button.addEventListener("click", () => openViewer(branch, index, button));
        item.append(button);
        grid.append(item);
    });
}

async function submit(event) {
    event.preventDefault();
    if (busy || search.disabled || !checkForm()) return;
    const gallery = gallerySelect.value;
    const galleryVersion = collect.get(gallery).version;
    const query = { reference, gallery, galleryVersion, text: modification.value.trim(), topK: topK.valueAsNumber };
    const preset = reference.preset;
    if (preset?.gallery_id === gallery && preset.modification === query.text) query.targetId = preset.target_id;
    const requests = methods.map(method => {
        const payload = new FormData(form);
        payload.set("image", reference.file);
        payload.set("modification", query.text);
        payload.set("mode", "keds");
        payload.set("rag_profile", method.profile);
        payload.set("gallery_version", galleryVersion);
        if (reference.gallery === gallery && reference.id) payload.set("reference_id", reference.id);
        return payload;
    });
    setBusy(true);
    active = null;
    setStage("loading");
    showFeedback("");
    phase("Đang tải ảnh lên…", "Đang gửi ảnh tham chiếu.");
    byId("results-title").focus({ preventScroll: true });
    if (matchMedia("(max-width: 760px)").matches) byId("results").scrollIntoView({ block: "start" });
    try {
        const responses = await Promise.allSettled(requests.map((payload, index) => postSearch(payload, index === 0)));
        const branches = responses.map((response, index) => {
            if (response.status === "rejected") throw response.reason;
            const result = response.value;
            const method = methods[index];
            if (result.gallery_id !== gallery || result.gallery_version !== galleryVersion ||
                result.details?.rag_profile !== method.profile || !Array.isArray(result.results)) {
                throw new Error("Máy chủ trả kết quả không khớp với truy vấn. Hãy làm mới rồi thử lại.");
            }
            const rows = result.results.filter(row => row.image_url === imagePath(gallery, row.image_id, galleryVersion));
            return { ...method, rows, latency: result.latency_ms, omitted: result.results.length - rows.length };
        });
        const snapshot = { ...query, branches, at: new Date() };
        history.unshift(snapshot);
        if (history.length > 6) history.pop();
        renderResults(snapshot);
    } catch (error) {
        setStage("empty");
        showFeedback(error.message, "error");
    } finally {
        setBusy(false);
        freeUnusedPhotos();
    }
}

function switchView(compare) {
    byId("view-compare").setAttribute("aria-pressed", String(compare));
    byId("view-single").setAttribute("aria-pressed", String(!compare));
    byId("viewer-reference-panel").hidden = !compare;
    byId("viewer-grid").classList.toggle("single", !compare);
}

function showImage(index) {
    const row = viewBranch.rows[index];
    if (!row) return;
    viewIndex = index;
    const result = byId("viewer-result");
    byId("viewer-error").hidden = true;
    byId("viewer-caption").textContent = viewBranch.label + " · Hạng " + row.rank + " · " + scoreLabel(row);
    byId("viewer-result-label").textContent = "#" + row.rank + " · " + row.image_id;
    result.alt = "Ảnh tìm được, hạng " + row.rank;
    result.src = row.image_url;
    byId("open-original").href = row.image_url;
    byId("image-previous").disabled = index === 0;
    byId("image-next").disabled = index === viewBranch.rows.length - 1;
    if (document.activeElement?.matches("#image-previous:disabled")) byId("image-next").focus();
    if (document.activeElement?.matches("#image-next:disabled")) byId("image-previous").focus();
}

function openViewer(branch, index, trigger) {
    viewBranch = branch;
    viewTrigger = trigger;
    byId("viewer-reference").src = active.reference.url;
    switchView(true);
    showImage(index);
    dialog.showModal();
}

function openHistory() {
    const list = byId("history-list");
    list.replaceChildren();
    byId("history-empty").hidden = Boolean(history.length);
    for (const snapshot of history) {
        const item = node("li");
        const button = node("button", "history-button");
        button.type = "button";
        const title = node("strong", "", snapshot.text);
        title.lang = "en";
        button.append(title, node("span", "", galleryName(snapshot.gallery) + " · " +
            resultCounts(snapshot) + " · " + times.format(snapshot.at)));
        button.addEventListener("click", () => {
            if (collect.has(snapshot.gallery)) gallerySelect.value = snapshot.gallery;
            modification.value = snapshot.text;
            topK.value = snapshot.topK;
            setReference(snapshot.reference);
            renderResults(snapshot);
            historyDialog.close();
            byId("results-title").focus();
        });
        item.append(button);
        list.append(item);
    }
    historyDialog.showModal();
}

byId("file-help").textContent = "JPEG, PNG, WebP, BMP · tối đa " + settings.maxUploadMb + " MB";
topK.max = settings.maxTopK;
topK.value = Math.min(6, settings.maxTopK);
modification.maxLength = settings.maxTextLength;
byId("progress-view").setAttribute("aria-live", "polite");
for (const id of ["pick-file", "replace-file"]) byId(id).addEventListener("click", () => fileInput.click());
byId("remove-file").addEventListener("click", () => {
    ++selection;
    search.disabled = false;
    setReference(undefined);
    byId("pick-file").focus();
});
fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
dropArea.addEventListener("dragover", event => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    if (!busy) dropArea.classList.add("dragging");
});
dropArea.addEventListener("dragleave", event => {
    if (!dropArea.contains(event.relatedTarget)) dropArea.classList.remove("dragging");
});
dropArea.addEventListener("drop", event => {
    event.preventDefault();
    dropArea.classList.remove("dragging");
    chooseFile(event.dataTransfer.files[0]);
});
for (const [control, error] of [[modification, "text-error"], [gallerySelect, "gallery-error"], [topK, "top-k-error"]]) {
    control.addEventListener("input", () => {
        setFieldError(error, control);
        updateFormStatus();
    });
}
form.addEventListener("submit", submit);
byId("refresh").addEventListener("click", refresh);
byId("jump-examples").addEventListener("click", () => {
    byId(byId("comparison-examples").hidden ? "example-title" : "comparison-example-title").focus();
});
byId("open-history").addEventListener("click", openHistory);
byId("open-guide").addEventListener("click", () => byId("guide-dialog").showModal());
for (const close of document.querySelectorAll(".close-dialog")) {
    close.addEventListener("click", () => close.closest("dialog").close());
}
byId("view-compare").addEventListener("click", () => switchView(true));
byId("view-single").addEventListener("click", () => switchView(false));
byId("image-previous").addEventListener("click", () => showImage(viewIndex - 1));
byId("image-next").addEventListener("click", () => showImage(viewIndex + 1));
byId("viewer-result").addEventListener("error", () => { byId("viewer-error").hidden = false; });
dialog.addEventListener("close", () => viewTrigger?.focus());
dialog.addEventListener("keydown", event => {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        showImage(viewIndex + (event.key === "ArrowLeft" ? -1 : 1));
    }
});
populateGalleries([]);
updateFormStatus();
refresh();
