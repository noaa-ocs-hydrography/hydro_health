import concurrent.futures
import fsspec
import logging
import os
import pathlib
import random
import s3fs
import shutil
import subprocess
import tempfile
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import rasterio

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from collections import defaultdict
from email.message import EmailMessage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

matplotlib.use("Agg")
GDAL_S3_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
}


class ReportBase:
    sender_email = "HH_validation@localhost"
    recipient_emails = [
        "stephen.patterson@noaa.gov",
        "aubrey.mccutchan@noaa.gov",
        "stephanie.watson@noaa.gov",
    ]

    def send_local_system_email(
        self,
        report_text: str,
        subject_line: str,
        attachment_path: Optional[str] = None,
    ) -> None:
        msg = EmailMessage()
        msg.set_content(report_text)
        msg["Subject"] = subject_line
        msg["From"] = self.sender_email
        msg["To"] = ", ".join(self.recipient_emails)

        if attachment_path and os.path.exists(attachment_path):
            with open(attachment_path, "rb") as f:
                msg.add_attachment(
                    f.read(),
                    maintype="application",
                    subtype="pdf",
                    filename=os.path.basename(attachment_path),
                )

        try:
            p = subprocess.Popen(
                ["/usr/sbin/sendmail", "-t", "-oi"],
                stdin=subprocess.PIPE,
                text=False,
            )
            p.communicate(msg.as_bytes())
            print("Email queued successfully.")
        except Exception as e:
            print(f"Failed to hand off email: {e}")


class DigitalCoastValidationReport(ReportBase):
    """
    Audits DigitalCoast GeoTIFF outputs against joined tileindex shapefiles
    across either a local outputs folder or an S3 bucket prefix.
    """

    def __init__(self, target_root: str, fs: Optional[fsspec.AbstractFileSystem] = None):
        """Initialize the validator for a local directory or s3:// URI."""

        self.raw_target = str(target_root)
        self.is_s3 = self.raw_target.startswith("s3://")
        self.excluded_dirs = {"unused_providers", "original", "distance_to_shore"}

        if fs is not None:
            self.fs = fs
        elif self.is_s3:
            self.fs = s3fs.S3FileSystem(anon=False)
        else:
            self.fs = fsspec.filesystem("file")

        if self.is_s3:
            self.clean_root = self.raw_target.replace("s3://", "").strip("/")
            self.display_target = f"s3://{self.clean_root}"
        else:
            self.clean_root = pathlib.Path(self.raw_target).resolve().as_posix()
            self.display_target = str(pathlib.Path(self.raw_target).resolve())

        self.temp_dir = tempfile.TemporaryDirectory()
        self.styles = getSampleStyleSheet()

    def _extract_provider_name(self, file_path: str) -> str:
        """Extract provider name from .../<ER_X>/.../DigitalCoast/<Provider>/..."""

        parts = pathlib.PurePosixPath(file_path).parts
        if "DigitalCoast" in parts:
            dc_idx = parts.index("DigitalCoast")
            if dc_idx + 1 < len(parts):
                return parts[dc_idx + 1]

        rel_path = file_path[len(self.clean_root) :].strip("/")
        rel_parts = rel_path.split("/")
        return rel_parts[0] if len(rel_parts) > 1 else "root"

    def _get_expected_tifs_from_shp(self, shp_path: str, all_keys: Set[str]) -> Set[str]:
        """Read joined shapefile (directly if local, or via staged sidecars if S3)."""

        if self.is_s3:
            shp_pure = pathlib.PurePosixPath(shp_path)
            stem_prefix = str(shp_pure.with_suffix(""))
            local_sub = tempfile.mkdtemp(dir=self.temp_dir.name)
            local_shp_path = os.path.join(local_sub, shp_pure.name)

            for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
                sidecar_key = f"{stem_prefix}{ext}"
                if sidecar_key in all_keys:
                    self.fs.get(sidecar_key, os.path.join(local_sub, f"{shp_pure.stem}{ext}"))
        else:
            local_shp_path = shp_path

        try:
            shp_df = gpd.read_file(local_shp_path)
            shp_df.columns = shp_df.columns.str.lower()

            if "tile" not in shp_df.columns or "url" not in shp_df.columns:
                return set()

            matched_urls = shp_df.loc[shp_df["tile"].notnull(), "url"].dropna().unique()
            expected = set()
            for raw_url in matched_urls:
                clean_url = str(raw_url).strip()
                if clean_url.lower().endswith(".tif"):
                    expected.add(clean_url.split("/")[-1])
            return expected

        except Exception as e:
            logging.warning(f"Failed to read joined shapefile {shp_path}: {e}")
            return set()

    def _get_single_crs(self, file_path: str) -> str:
        """Read only the CRS header of a single raster."""

        env_opts = GDAL_S3_ENV if self.is_s3 else {}
        try:
            with rasterio.Env(**env_opts):
                with self.fs.open(file_path, "rb") as f_obj:
                    with rasterio.open(f_obj) as src:
                        if src.crs:
                            epsg = src.crs.to_epsg()
                            return f"EPSG:{epsg}" if epsg else str(src.crs)
                        return "Missing CRS"
        except Exception as e:
            return f"Read Error ({type(e).__name__})"

    def _render_sample_image(self, provider: str, chosen_file: str) -> Optional[str]:
        """Render a decimated low-resolution raster thumbnail."""

        env_opts = GDAL_S3_ENV if self.is_s3 else {}
        try:
            with rasterio.Env(**env_opts):
                with self.fs.open(chosen_file, "rb") as f_obj:
                    with rasterio.open(f_obj) as src:
                        max_dim = 400
                        scale = min(max_dim / src.width, max_dim / src.height, 1.0)
                        out_shape = (
                            1,
                            max(1, int(src.height * scale)),
                            max(1, int(src.width * scale)),
                        )
                        data = src.read(1, out_shape=out_shape, masked=True)

                        fig, ax = plt.subplots(figsize=(5.5, 2.8), dpi=120)
                        im = ax.imshow(data, cmap="viridis")
                        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
                        cbar.ax.tick_params(labelsize=8)
                        ax.set_title(
                            f"Sample Decimated Read: {chosen_file.split('/')[-1]}",
                            fontsize=8,
                            pad=6,
                        )
                        ax.tick_params(labelsize=7)

                        preview_path = os.path.join(self.temp_dir.name, f"{provider}_preview.png")
                        fig.tight_layout()
                        fig.savefig(preview_path, bbox_inches="tight")
                        plt.close(fig)
                        return preview_path
        except Exception as e:
            logging.warning(f"Failed to generate thumbnail for {chosen_file}: {e}")
            return None

    def _inspect_provider_rasters(
        self, provider: str, files: List[str], max_workers: int = 16
    ) -> Tuple[List[str], Optional[str], str]:
        """Extract all unique CRSs concurrently and build a single visual preview."""

        if not files:
            return ["None detected"], None, "N/A"

        chosen_file = random.choice(files)
        preview_image_path = self._render_sample_image(provider, chosen_file)

        crs_set: Set[str] = set()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for crs_result in executor.map(self._get_single_crs, files):
                crs_set.add(crs_result)

        return sorted(list(crs_set)), preview_image_path, chosen_file.split("/")[-1]

    def _collect_inventory(self) -> Dict[str, Dict[str, Any]]:
        """Walk target root to compare expected files from shapefiles against actual GeoTIFFs."""

        all_objects = self.fs.find(self.clean_root, detail=True)
        all_keys = set(all_objects.keys())

        providers = defaultdict(
            lambda: {
                "count": 0,
                "size_bytes": 0,
                "files": [],
                "shp_files": [],
                "expected_names": set(),
                "actual_names": set(),
                "missing_files": [],
            }
        )

        for path, meta in all_objects.items():
            if meta.get("type") == "directory":
                continue

            parts = pathlib.PurePosixPath(path).parts
            if "DigitalCoast" not in parts:
                continue

            # Skip ignored subfolders (e.g. unused_providers, original, distance_to_shore)
            if any(part in self.excluded_dirs for part in parts):
                continue

            lower_path = path.lower()
            if lower_path.endswith((".tif", ".tiff")):
                provider = self._extract_provider_name(path)
                providers[provider]["count"] += 1
                providers[provider]["size_bytes"] += meta.get("size", 0)
                providers[provider]["files"].append(path)
                providers[provider]["actual_names"].add(path.split("/")[-1])

            elif "index" in lower_path and lower_path.endswith(".shp"):
                provider = self._extract_provider_name(path)
                providers[provider]["shp_files"].append(path)

        for provider, info in providers.items():
            expected_names: Set[str] = set()
            for shp_path in info["shp_files"]:
                expected_names.update(self._get_expected_tifs_from_shp(shp_path, all_keys))

            info["expected_names"] = expected_names
            info["missing_files"] = sorted(list(expected_names - info["actual_names"]))

        return dict(providers)

    def _build_summary_data(self, inventory: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compute shared summary rows and totals for both PDF and plaintext email."""

        all_providers = sorted(list(inventory.keys()))
        rows = []
        total_expected = 0
        total_downloaded = 0
        total_bytes = 0

        for provider in all_providers:
            info = inventory[provider]
            actual_cnt = info["count"]
            has_shp = len(info["shp_files"]) > 0
            expected_cnt = len(info["expected_names"]) if has_shp else actual_cnt
            missing_cnt = len(info["missing_files"])

            size_mb = info["size_bytes"] / (1024 * 1024)
            size_str = f"{size_mb:.1f} MB" if size_mb < 1024 else f"{size_mb / 1024:.2f} GB"

            total_expected += expected_cnt
            total_downloaded += actual_cnt
            total_bytes += info["size_bytes"]

            if not has_shp:
                status = "NO INDEX SHP"
                is_pass = False
            elif expected_cnt == 0 and actual_cnt == 0:
                status = "EMPTY (0 tiles)"
                is_pass = True
            elif missing_cnt == 0 and expected_cnt == actual_cnt:
                status = "OK (100%)"
                is_pass = True
            elif actual_cnt == 0:
                status = f"FAILED (0/{expected_cnt})"
                is_pass = False
            else:
                status = (
                    f"MISMATCH (-{missing_cnt} files)"
                    if missing_cnt > 0
                    else f"EXTRA (+{actual_cnt - expected_cnt} files)"
                )
                is_pass = False

            rows.append(
                {
                    "provider": provider,
                    "expected_display": str(expected_cnt) if has_shp else "No SHP",
                    "actual": actual_cnt,
                    "size_str": size_str,
                    "status": status,
                    "is_pass": is_pass,
                    "missing_files": info["missing_files"],
                }
            )

        total_mb = total_bytes / (1024 * 1024)
        total_size_label = f"{total_mb:.1f} MB" if total_mb < 1024 else f"{total_mb / 1024:.2f} GB"
        overall_status = (
            "ALL PASS"
            if total_expected == total_downloaded and total_downloaded > 0
            else "AUDIT DEFICIT"
        )

        return {
            "rows": rows,
            "total_expected": total_expected,
            "total_downloaded": total_downloaded,
            "total_size_label": total_size_label,
            "overall_status": overall_status,
            "provider_count": len(all_providers),
        }

    def generate_text_report(
        self,
        inventory: Optional[Dict[str, Dict[str, Any]]] = None,
        saved_pdf_location: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Build an ASCII-formatted email body and subject line."""

        if inventory is None:
            inventory = self._collect_inventory()
        if not inventory:
            raise FileNotFoundError(
                f"No GeoTIFFs or tileindex shapefiles found under {self.display_target}"
            )

        summary = self._build_summary_data(inventory)
        run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        actual_label = "Actual (S3)" if self.is_s3 else "Actual (Loc)"

        lines = [
            "============== DIGITALCOAST VALIDATION AUDIT REPORT ==============",
            f"Target Location : {self.display_target}",
            f"Timestamp       : {run_date}",
            f"Providers       : {summary['provider_count']}",
            "-" * 78,
            f"{'Provider':<28} | {'Expected':<10} | {actual_label:<12} | {'Volume':<10} | {'Status'}",
            "-" * 78,
        ]

        for r in summary["rows"]:
            lines.append(
                f"{r['provider'][:28]:<28} | {r['expected_display']:<10} | "
                f"{r['actual']:<12} | {r['size_str']:<10} | {r['status']}"
            )

        lines.extend(
            [
                "-" * 78,
                f"{'TOTALS':<28} | {summary['total_expected']:<10} | "
                f"{summary['total_downloaded']:<12} | {summary['total_size_label']:<10} | "
                f"{summary['overall_status']}",
                "==================================================================",
            ]
        )

        failed_rows = [r for r in summary["rows"] if r["missing_files"]]
        if failed_rows:
            lines.append("\nMISSING FILE DETAILS:")
            for r in failed_rows:
                preview = ", ".join(r["missing_files"][:5])
                if len(r["missing_files"]) > 5:
                    preview += f" ... (+{len(r['missing_files']) - 5} more)"
                lines.append(f"  * {r['provider']}: {preview}")

        if saved_pdf_location:
            lines.append(f"\nFull PDF report (with raster previews): {saved_pdf_location}")

        subject = (
            f"DigitalCoast Validation [{summary['overall_status']}]: "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
        )
        return "\n".join(lines), subject

    def generate_pdf(
        self,
        output_pdf_filename: str = "DigitalCoast_Validation_Report.pdf",
        inventory: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        """Compile executive audit table, provider summaries, and thumbnails into a PDF."""

        if inventory is None:
            inventory = self._collect_inventory()

        all_providers = sorted(list(inventory.keys()))
        if not all_providers:
            raise FileNotFoundError(
                f"No GeoTIFFs or tileindex shapefiles found under {self.display_target}"
            )

        summary = self._build_summary_data(inventory)
        local_pdf_path = os.path.join(self.temp_dir.name, os.path.basename(output_pdf_filename))

        doc = SimpleDocTemplate(
            local_pdf_path,
            pagesize=letter,
            rightMargin=0.5 * inch,
            leftMargin=0.5 * inch,
            topMargin=0.5 * inch,
            bottomMargin=0.5 * inch,
        )

        story = []

        title_style = ParagraphStyle(
            "DocTitle",
            parent=self.styles["Title"],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#1A365D"),
            alignment=0,
        )
        meta_style = ParagraphStyle(
            "MetaText", parent=self.styles["Normal"], fontSize=9, leading=13
        )
        h2_style = ParagraphStyle(
            "H2",
            parent=self.styles["Heading2"],
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#1A365D"),
        )
        provider_title_style = ParagraphStyle(
            "ProviderTitle",
            parent=self.styles["Heading3"],
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#2B6CB0"),
        )
        tbl_head_style = ParagraphStyle(
            "TblHead",
            parent=self.styles["Normal"],
            fontSize=8.5,
            leading=10,
            fontName="Helvetica-Bold",
            textColor=colors.white,
        )
        tbl_cell_style = ParagraphStyle(
            "TblCell", parent=self.styles["Normal"], fontSize=8, leading=10
        )
        tbl_pass_style = ParagraphStyle(
            "TblPass",
            parent=self.styles["Normal"],
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#22543D"),
            fontName="Helvetica-Bold",
        )
        tbl_fail_style = ParagraphStyle(
            "TblFail",
            parent=self.styles["Normal"],
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#9B2C2C"),
            fontName="Helvetica-Bold",
        )

        run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        # Header Section
        story.append(Paragraph("DigitalCoast Ingestion & Validation Audit", title_style))
        story.append(Spacer(1, 0.08 * inch))
        story.append(
            Paragraph(
                f"<b>Target Location:</b> {self.display_target}<br/>"
                f"<b>Timestamp:</b> {run_date} | <b>Monitored Providers:</b> {summary['provider_count']}",
                meta_style,
            )
        )
        story.append(Spacer(1, 0.2 * inch))

        # Executive Summary Table
        story.append(Paragraph("Execution Summary Audit", h2_style))
        story.append(Spacer(1, 0.05 * inch))

        actual_col_label = "Actual (S3)" if self.is_s3 else "Actual (Local)"
        summary_table_data = [
            [
                Paragraph("Provider", tbl_head_style),
                Paragraph("Target (Exp)", tbl_head_style),
                Paragraph(actual_col_label, tbl_head_style),
                Paragraph("Volume", tbl_head_style),
                Paragraph("Status / Verdict", tbl_head_style),
            ]
        ]

        for r in summary["rows"]:
            verdict_style = tbl_pass_style if r["is_pass"] else tbl_fail_style
            summary_table_data.append(
                [
                    Paragraph(f"<b>{r['provider']}</b>", tbl_cell_style),
                    Paragraph(r["expected_display"], tbl_cell_style),
                    Paragraph(str(r["actual"]), tbl_cell_style),
                    Paragraph(r["size_str"], tbl_cell_style),
                    Paragraph(r["status"], verdict_style),
                ]
            )

        overall_status = summary["overall_status"]
        summary_table_data.append(
            [
                Paragraph("<b>TOTALS</b>", tbl_cell_style),
                Paragraph(f"<b>{summary['total_expected']}</b>", tbl_cell_style),
                Paragraph(f"<b>{summary['total_downloaded']}</b>", tbl_cell_style),
                Paragraph(f"<b>{summary['total_size_label']}</b>", tbl_cell_style),
                Paragraph(
                    f"<b>{overall_status}</b>",
                    tbl_pass_style if overall_status == "ALL PASS" else tbl_fail_style,
                ),
            ]
        )

        summary_table = Table(
            summary_table_data,
            colWidths=[2.6 * inch, 1.0 * inch, 1.0 * inch, 1.1 * inch, 1.8 * inch],
        )
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                    ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#EDF2F7")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#F7FAFC")]),
                ]
            )
        )

        story.append(summary_table)
        story.append(Spacer(1, 0.25 * inch))

        # Detailed Provider Inspection
        story.append(Paragraph("Detailed Provider Inspection", h2_style))
        story.append(Spacer(1, 0.05 * inch))

        storage_label = "S3" if self.is_s3 else "Local"
        for provider in all_providers:
            info = inventory[provider]
            has_shp = len(info["shp_files"]) > 0
            expected_cnt = len(info["expected_names"]) if has_shp else "No Index SHP"

            crs_list, img_path, sample_file = self._inspect_provider_rasters(
                provider, info["files"]
            )
            crs_display = ", ".join(crs_list) if crs_list else "None detected"
            size_mb = info["size_bytes"] / (1024 * 1024)
            size_label = (
                f"{size_mb:.2f} MB" if size_mb < 1024 else f"{size_mb / 1024:.2f} GB"
            )

            provider_rows = [
                [
                    Paragraph("<b>Target Expected:</b>", tbl_cell_style),
                    Paragraph(str(expected_cnt), tbl_cell_style),
                ],
                [
                    Paragraph(f"<b>Downloaded ({storage_label}):</b>", tbl_cell_style),
                    Paragraph(f"{info['count']} rasters ({size_label})", tbl_cell_style),
                ],
                [
                    Paragraph("<b>CRS Detected:</b>", tbl_cell_style),
                    Paragraph(crs_display, tbl_cell_style),
                ],
                [
                    Paragraph("<b>Sample Raster:</b>", tbl_cell_style),
                    Paragraph(sample_file, tbl_cell_style),
                ],
            ]

            if info["missing_files"]:
                missing_preview = ", ".join(info["missing_files"][:3])
                if len(info["missing_files"]) > 3:
                    missing_preview += f" ... (+{len(info['missing_files']) - 3} more)"
                provider_rows.append(
                    [
                        Paragraph("<b>Missing Files:</b>", tbl_cell_style),
                        Paragraph(missing_preview, tbl_fail_style),
                    ]
                )

            card_table = Table(provider_rows, colWidths=[1.5 * inch, 6.0 * inch])
            card_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#EDF2F7")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )

            elements = [
                Paragraph(f"Provider: <b>{provider}</b>", provider_title_style),
                Spacer(1, 0.04 * inch),
                card_table,
                Spacer(1, 0.08 * inch),
            ]

            if img_path and os.path.exists(img_path):
                elements.append(RLImage(img_path, width=4.8 * inch, height=2.4 * inch))

            elements.append(Spacer(1, 0.2 * inch))
            story.append(KeepTogether(elements))

        doc.build(story)
        return local_pdf_path

    def save_report(
        self, local_pdf_path: str, destination_uri: Optional[str] = None
    ) -> str:
        """Save the generated PDF into <target_root>/reports/ (locally or in S3)."""

        filename = os.path.basename(local_pdf_path)

        if self.is_s3:
            target_path = (
                destination_uri.replace("s3://", "").strip("/")
                if destination_uri
                else f"{self.clean_root}/reports/{filename}"
            )
            self.fs.put(local_pdf_path, target_path)
            return f"s3://{target_path}"

        out_path = (
            pathlib.Path(destination_uri)
            if destination_uri
            else pathlib.Path(self.clean_root) / "reports" / filename
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_pdf_path, out_path)
        return str(out_path)

    def cleanup(self) -> None:
        """Release temporary preview images, staged shapefiles, and draft PDF."""

        self.temp_dir.cleanup()