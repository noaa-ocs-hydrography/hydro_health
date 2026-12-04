import pathlib
import sys

HH_MODEL = pathlib.Path(__file__).parents[2]
sys.path.append(str(HH_MODEL))

from hydro_health.helpers.tools import get_config_item, get_environment
from hydro_health.helpers.validation_reports import DigitalCoastValidationReport

INPUTS = pathlib.Path(__file__).parents[3] / 'inputs'
OUTPUTS = pathlib.Path(__file__).parents[3] / 'outputs'


def run_digital_coast_validation(env: str) -> None:
    """Run post-download validation audit against either local outputs or S3."""

    print("Generating DigitalCoast validation and auditing report...")

    if env == "local":
        target_root = str(pathlib.Path(OUTPUTS))
    else:
        bucket_name = get_config_item("SHARED", "OUTPUT_BUCKET")
        target_root = f"s3://{bucket_name}"

    validator = DigitalCoastValidationReport(target_root=target_root)

    try:
        inventory = validator._collect_inventory()

        # Build PDF
        pdf_name = "DigitalCoast_Validation_Report.pdf"
        local_pdf = validator.generate_pdf(
            output_pdf_filename=pdf_name,
            inventory=inventory,
        )
        saved_location = validator.save_report(local_pdf)
        print(f"Audit report saved successfully to: {saved_location}")

        # Build email body text
        report_text, subject = validator.generate_text_report(
            inventory=inventory,
            saved_pdf_location=saved_location,
        )
        print(report_text)

        if env == 'aws':
            validator.send_local_system_email(report_text, subject)

    except Exception as e:
        print(f"Validation report generation encountered an error: {e}")
    finally:
        validator.cleanup()


def main() -> None:
    env = get_environment()
    run_digital_coast_validation(env)


if __name__ == "__main__":
    main()