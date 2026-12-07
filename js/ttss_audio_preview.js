import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "ComfyUI-TTSS.AudioPreview",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "TTSSPreviewAudio" || nodeData.name === "TTSSSaveAudio") {
            const onExecuted = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function(message) {
                if (onExecuted) onExecuted.apply(this, arguments);
                
                if (message && message.audio) {
                    // Remove existing audio widgets
                    if (this.widgets) {
                        for (let i = this.widgets.length - 1; i >= 0; i--) {
                            if (this.widgets[i].type === "audio_preview") {
                                this.widgets[i].onRemove?.();
                                this.widgets.splice(i, 1);
                            }
                        }
                    }

                    for (const audio of message.audio) {
                        const src = api.apiURL(`/view?filename=${encodeURIComponent(audio.filename)}&type=${audio.type}&subfolder=${encodeURIComponent(audio.subfolder || "")}`);
                        
                        const el = document.createElement("audio");
                        el.controls = true;
                        el.src = src;
                        el.style.width = "100%";
                        el.style.marginTop = "5px";
                        
                        const widget = this.addDOMWidget("audio_preview", "audio_preview", el, { serialize: false });
                    }
                    this.setSize(this.computeSize());
                    app.graph.setDirtyCanvas(true, true);
                }
            };
        }
    }
});
