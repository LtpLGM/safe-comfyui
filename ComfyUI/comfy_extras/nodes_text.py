import os
import json
from typing_extensions import override
from comfy_api.latest import io, ComfyExtension, ui
import folder_paths
from safe_comfyui import is_safe_mode
from safe_comfyui.encrypted_store import encrypted_store


class SaveTextNode(io.ComfyNode):
    """Save text content to .txt, .md, or .json."""

    FORMAT_EXTENSIONS = {
        "txt": "txt",
        "csv": "csv",
        "md": "md",
        "json": "json",
    }

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SaveText",
            search_aliases=["save text", "write text", "export text"],
            display_name="Save Text",
            category="text",
            description="Save text content to a file in the output directory.",
            inputs=[
                io.String.Input("text", force_input=True),
                io.String.Input("filename_prefix", default="ComfyUI"),
                io.Combo.Input("format", options=list(cls.FORMAT_EXTENSIONS), default="txt"),
            ],
            outputs=[io.String.Output(display_name="text")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, text, filename_prefix, format):
        extension = cls.FORMAT_EXTENSIONS.get(format)
        if extension is None:
            raise ValueError(f"Unsupported text format: {format!r}")

        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),
            1,
            1,
        )

        if is_safe_mode():
            encrypted_store.makedirs(full_output_folder, exist_ok=True)
            while encrypted_store.exists(os.path.join(full_output_folder, f"{filename}_{counter:05}.{extension}")):
                counter += 1

        file = f"{filename}_{counter:05}.{extension}"
        filepath = os.path.join(full_output_folder, file)

        if extension == "json":
            # tries to pretty print otherwise saves normally
            try:
                data = json.loads(text)
                rendered = json.dumps(data, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                rendered = text
        else:
            rendered = text

        if is_safe_mode():
            encrypted_store.write_text(filepath, rendered, encoding="utf-8")
        else:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(rendered)

        return io.NodeOutput(
            text,
            ui={
                "text": (text,),
                "files": [
                    ui.SavedResult(file, subfolder, io.FolderType.output)
                ]
            }
        )

class TextExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            SaveTextNode
        ]

async def comfy_entrypoint() -> TextExtension:
    return TextExtension()
