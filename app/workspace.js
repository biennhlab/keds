() => {
    const get = (id) => document.getElementById(id);
    const observe = (element, update, options = { childList: true, subtree: true }) => {
        update();
        new MutationObserver(update).observe(element, options);
    };

    function enhanceWorkspace() {
        const workspace = get("keds-workspace");
        const reference = get("keds-reference");
        const status = get("keds-status");
        const viewer = get("keds-viewer");
        if (!workspace || !reference || !status || !viewer || !get("keds-settings")) return false;

        document.documentElement.lang = "vi";
        workspace.setAttribute("role", "main");
        workspace.tabIndex = -1;
        const inputs = get("keds-inputs");
        const refresh = get("keds-refresh");
        const topK = get("keds-top-k");
        const comparison = get("keds-compare");
        const board = get("keds-board");
        const results = get("keds-results");
        const settings = get("keds-settings");
        const uploader = "[aria-dropeffect]";

        observe(reference, () => {
            const upload = reference.querySelector(uploader);
            if (upload) {
                upload.setAttribute("aria-label", "Chọn ảnh tham chiếu");
                upload.setAttribute("aria-describedby", "keds-reference-help");
                const copy = upload.firstElementChild;
                for (const node of copy?.childNodes ?? []) {
                    if (node.nodeType !== Node.TEXT_NODE) continue;
                    if (node.textContent.includes("Drop Image Here")) node.textContent = "Kéo ảnh vào đây";
                    if (node.textContent.includes("Click to Upload")) node.textContent = "";
                }
                const separator = copy?.querySelector(".or");
                if (separator?.textContent.includes("- or -")) separator.textContent = "hoặc chọn tệp";
            }
            const file = reference.querySelector('input[type="file"]');
            if (file) {
                file.accept = "image/jpeg,image/png,image/webp,image/bmp,.jpg,.jpeg,.png,.webp,.bmp";
                file.setAttribute("aria-label", "Tệp ảnh tham chiếu");
            }
            const labels = {
                "Upload file": "Tải tệp lên",
                "Paste from clipboard": "Dán ảnh từ bộ nhớ tạm",
                "Fullscreen": "Xem ảnh tham chiếu toàn màn hình",
                "Remove Image": "Xóa ảnh tham chiếu",
            };
            for (const button of reference.querySelectorAll("button[aria-label]")) {
                const label = labels[button.getAttribute("aria-label")];
                if (!label) continue;
                button.setAttribute("aria-label", label);
                if (button.hasAttribute("title")) button.title = label;
            }
            for (const photo of reference.querySelectorAll("img")) {
                if (photo.alt !== "Ảnh tham chiếu") photo.alt = "Ảnh tham chiếu";
            }
        }, { childList: true, subtree: true, attributes: true, attributeFilter: ["alt"] });
        reference.addEventListener("dragover", (event) => {
            if (event.target.closest(uploader)) reference.dataset.dragging = "true";
        }, true);
        reference.addEventListener("dragleave", (event) => {
            if (!reference.contains(event.relatedTarget)) delete reference.dataset.dragging;
        }, true);
        reference.addEventListener("drop", () => delete reference.dataset.dragging, true);

        let fromCompare = false;
        comparison?.addEventListener("click", () => { fromCompare = true; });
        let latestMessage;
        let invalidControl;
        observe(status, () => {
            const message = status.querySelector(".keds-message, .keds-summary");
            if (message === latestMessage) return;
            latestMessage = message;
            const pending = message?.classList.contains("loading") ?? false;
            inputs.inert = pending;
            refresh.inert = pending;
            topK.inert = pending;
            settings.inert = pending;
            results?.setAttribute("aria-busy", String(pending));
            if (pending && (fromCompare || matchMedia("(max-width: 740px)").matches)) {
                board.scrollIntoView({ block: "start" });
            }
            if (pending) fromCompare = false;
            invalidControl?.removeAttribute("aria-invalid");
            invalidControl?.removeAttribute("aria-errormessage");
            const invalid = message?.dataset.focus;
            invalidControl = null;
            if (invalid) {
                invalidControl = get(invalid)?.querySelector(uploader + ", textarea, input:not([type=file])");
                invalidControl?.setAttribute("aria-invalid", "true");
                invalidControl?.setAttribute("aria-errormessage", "keds-error-tip");
                invalidControl?.focus();
            }
        });

        for (const [id, selector, name] of [
            ["keds-modification", "textarea", "modification"],
            ["keds-gallery", "input", "gallery"],
            ["keds-example", "input", "example"],
            ["keds-top-k", "input", "top_k"],
        ]) {
            const wrapper = get(id);
            if (!wrapper) continue;
            observe(wrapper, () => {
                const input = wrapper.querySelector(selector);
                if (!input) return;
                input.autocomplete = "off";
                input.name = name;
                if (id === "keds-example") input.placeholder = "Chọn ví dụ…";
            });
        }

        const image = viewer.querySelector("img");
        const title = get("keds-viewer-title");
        const close = viewer.querySelector('[data-viewer="close"]');
        const previous = viewer.querySelector('[data-viewer="previous"]');
        const next = viewer.querySelector('[data-viewer="next"]');
        const original = viewer.querySelector('[data-viewer="original"]');
        const imageError = viewer.querySelector(".keds-viewer-error");
        let images = [];
        let selected = 0;
        let trigger;

        function show(position) {
            selected = position;
            const photo = images[selected];
            const caption = photo.alt.replace(/\s+/g, " ");
            title.textContent = caption;
            image.alt = caption;
            image.hidden = false;
            imageError.hidden = true;
            image.src = photo.currentSrc || photo.src;
            original.href = image.src;
            previous.disabled = selected === 0;
            next.disabled = selected === images.length - 1;
            if (document.activeElement === previous && previous.disabled) next.focus();
            if (document.activeElement === next && next.disabled) previous.focus();
        }

        for (const grid of document.querySelectorAll(".keds-photo-grid")) {
            const thumbnail = ".thumbnail-lg";
            observe(grid, () => {
                for (const button of grid.querySelectorAll(thumbnail)) {
                    const photo = button.querySelector("img");
                    if (!photo) continue;
                    photo.width = 300;
                    photo.height = 240;
                    button.setAttribute("aria-label", "Xem ảnh " + photo.alt.replace(/\s+/g, " "));
                    button.setAttribute("aria-haspopup", "dialog");
                }
            }, { childList: true, subtree: true, characterData: true });
            grid.addEventListener("click", (event) => {
                const button = event.target.closest(thumbnail);
                if (!button?.querySelector("img") || !viewer.showModal) return;
                event.stopPropagation();
                images = Array.from(grid.querySelectorAll(thumbnail + " img"));
                trigger = button;
                show(images.indexOf(button.querySelector("img")));
                viewer.showModal();
            }, true);
        }

        image.addEventListener("error", () => {
            image.hidden = true;
            imageError.hidden = false;
        });
        close.addEventListener("click", () => viewer.close());
        previous.addEventListener("click", () => show(selected - 1));
        next.addEventListener("click", () => show(selected + 1));
        viewer.addEventListener("keydown", (event) => {
            if (event.key === "ArrowLeft" && !previous.disabled) {
                event.preventDefault();
                show(selected - 1);
            } else if (event.key === "ArrowRight" && !next.disabled) {
                event.preventDefault();
                show(selected + 1);
            }
        });
        viewer.addEventListener("close", () => trigger?.focus());
        return true;
    }

    if (!enhanceWorkspace()) {
        const observer = new MutationObserver(() => {
            if (enhanceWorkspace()) observer.disconnect();
        });
        observer.observe(document.body, { childList: true, subtree: true });
    }
}
