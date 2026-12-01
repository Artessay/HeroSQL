import logging
import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

import requests


_METADATA_PROBE_TIMEOUT_SECONDS = 5.0
_SQLPLAN_RUNTIME_CLASS = "edu.rihong.sqlplan.SqlPlanApplication"


@dataclass(frozen=True)
class CalciteMetadataResult:
    """Best-effort identity result for the running logical-plan service."""

    status: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None
    http_status: int | None = None
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "status": self.status,
            "metadata": dict(self.metadata),
        }
        if self.reason is not None:
            result["reason"] = self.reason
        if self.http_status is not None:
            result["http_status"] = self.http_status
        if self.error_type is not None:
            result["error_type"] = self.error_type
        return result


class CalciteClientError(RuntimeError):
    """Base class for expected errors returned by the Calcite client."""


class CalciteDependencyError(CalciteClientError):
    """The Calcite dependency could not reliably serve the request."""


class CalciteTransportError(CalciteDependencyError):
    """The request could not be transported to or from Calcite."""


class CalciteTimeoutError(CalciteDependencyError):
    """Calcite did not answer within the configured request timeout."""


class CalciteProtocolError(CalciteDependencyError):
    """Calcite answered, but the response did not follow the expected protocol."""


class LogicalPlanGenerationError(CalciteClientError):
    """Calcite was reachable but could not generate a plan for this SQL query."""


class CalciteClient:
    """
    A class to analyze and retrieve the logical query plan for SQL statements.
    
    This class provides functionality to connect to a calcite,
    get logical query plan, and format the results for analysis.
    """
    
    # The bundled service reserves 422 for an explicit, query-specific
    # LogicalPlanGenerationException. A generic 400 is a request/protocol
    # failure and must never be converted into an optimistic verifier result.
    PLAN_GENERATION_ERROR_STATUSES = frozenset({422})
    UNAVAILABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        calcite_url: str = "http://localhost:8080/plan/",
        request_timeout_seconds: float = 10.0,
    ):
        """
        Initialize the query plan analyzer with a database path.
        
        Args:
            calcite_url: Base URL of the Calcite plan service.
            request_timeout_seconds: Timeout applied to each Calcite HTTP request.
        """
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be greater than zero")

        self.calcite_url = calcite_url
        self.metadata_url = calcite_url.rstrip("/") + "/metadata"
        self.request_timeout_seconds = request_timeout_seconds
        self.metadata_timeout_seconds = min(
            request_timeout_seconds,
            _METADATA_PROBE_TIMEOUT_SECONDS,
        )

    def fetch_metadata(self) -> CalciteMetadataResult:
        """Probe and strictly normalize the running sqlplan artifact identity."""

        try:
            response = requests.get(
                self.metadata_url,
                timeout=self.metadata_timeout_seconds,
            )
        except requests.RequestException as exc:
            return CalciteMetadataResult(
                status="unavailable",
                reason="transport_error",
                error_type=type(exc).__name__,
            )
        except Exception as exc:
            return CalciteMetadataResult(
                status="unavailable",
                reason="client_error",
                error_type=type(exc).__name__,
            )

        status_code = getattr(response, "status_code", None)
        if not isinstance(status_code, int):
            return CalciteMetadataResult(
                status="unknown",
                reason="invalid_http_status",
            )
        if not 200 <= status_code < 300:
            reason = (
                "metadata_endpoint_not_found"
                if status_code in {404, 405}
                else "metadata_http_error"
            )
            return CalciteMetadataResult(
                status="unavailable",
                reason=reason,
                http_status=status_code,
            )

        try:
            data = response.json()
        except (TypeError, ValueError) as exc:
            return CalciteMetadataResult(
                status="unknown",
                reason="invalid_json",
                http_status=status_code,
                error_type=type(exc).__name__,
            )
        if not isinstance(data, Mapping):
            return CalciteMetadataResult(
                status="unknown",
                reason="invalid_payload",
                http_status=status_code,
            )

        metadata, error_field = self._normalize_metadata(data)
        if metadata is None:
            return CalciteMetadataResult(
                status="unknown",
                reason=f"invalid_metadata:{error_field}",
                http_status=status_code,
            )
        return CalciteMetadataResult(
            status="available",
            metadata=metadata,
            http_status=status_code,
        )

    @classmethod
    def _normalize_metadata(
        cls,
        data: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        metadata_version = data.get("metadata_version")
        if metadata_version != 1 or isinstance(metadata_version, bool):
            return None, "metadata_version"
        if data.get("service") != "sqlplan":
            return None, "service"
        runtime_class = cls._non_empty_text(data.get("runtime_class"))
        if runtime_class != _SQLPLAN_RUNTIME_CLASS:
            return None, "runtime_class"
        artifact = data.get("artifact")
        if not isinstance(artifact, Mapping):
            return None, "artifact"
        if artifact.get("kind") != "jar":
            return None, "artifact.kind"
        artifact_sha256 = cls._sha256(artifact.get("sha256"))
        if artifact_sha256 is None:
            return None, "artifact.sha256"
        return (
            {
                "metadata_version": 1,
                "service": "sqlplan",
                "runtime_class": runtime_class,
                "artifact": {
                    "kind": "jar",
                    "sha256": artifact_sha256,
                },
            },
            None,
        )

    @staticmethod
    def _non_empty_text(value: Any) -> str | None:
        return value.strip() if isinstance(value, str) and value.strip() else None

    @staticmethod
    def _sha256(value: Any) -> str | None:
        if not isinstance(value, str) or len(value) != 64:
            return None
        normalized = value.lower()
        if any(character not in "0123456789abcdef" for character in normalized):
            return None
        return normalized


    def sql_to_logical_plan(self, db_path: str, sql: str, format: str = "text") -> Optional[str]:
        """
        Get the logical query plan for a given SQL statement.
        
        Args:
            sql: The SQL statement to analyze
            
        Returns:
            A dictionary containing the query plan if successful, None otherwise
        """
        assert format in ["text", "xml", "json"]

        payload = {
            "dbPath": db_path,
            "sql": sql
        }
        calcite_url = os.path.join(self.calcite_url, format)
        logging.debug(f"Sending payload {payload} to {calcite_url}")
        
        try:
            response = requests.post(
                calcite_url,
                json=payload,
                timeout=self.request_timeout_seconds,
            )
        except requests.Timeout as exc:
            raise CalciteTimeoutError(
                f"Calcite request timed out after {self.request_timeout_seconds:g} seconds"
            ) from exc
        except (
            requests.exceptions.InvalidSchema,
            requests.exceptions.InvalidURL,
            requests.exceptions.MissingSchema,
            requests.exceptions.TooManyRedirects,
        ) as exc:
            raise CalciteProtocolError("Invalid Calcite endpoint or redirect response") from exc
        except requests.ConnectionError as exc:
            raise CalciteTransportError("Could not connect to the Calcite service") from exc
        except requests.RequestException as exc:
            raise CalciteProtocolError("Invalid HTTP exchange with the Calcite service") from exc

        if response.status_code != 200:
            message = f"Calcite returned HTTP {response.status_code}"
            if response.status_code in self.PLAN_GENERATION_ERROR_STATUSES:
                raise LogicalPlanGenerationError(message)
            if response.status_code in self.UNAVAILABLE_STATUSES:
                raise CalciteTransportError(message)
            raise CalciteProtocolError(message)

        logical_plan: str = response.text.strip()
        if not logical_plan:
            raise CalciteProtocolError("Calcite returned an empty logical-plan response")

        if format == "xml":
            try:
                root = ET.fromstring(logical_plan)
            except ET.ParseError as exc:
                raise CalciteProtocolError("Calcite returned malformed logical-plan XML") from exc
            self._validate_plan_xml(root)

        return logical_plan

    @classmethod
    def _validate_plan_xml(cls, node: ET.Element) -> None:
        """Validate the structural contract emitted by RelGraphXmlWriter."""

        if node.tag != "RelNode" or not node.attrib.get("type"):
            raise CalciteProtocolError(
                "Calcite XML response is not a logical-plan RelNode"
            )
        inputs = node.find("./Inputs")
        if inputs is None:
            raise CalciteProtocolError("Calcite logical-plan RelNode has no Inputs element")
        for prop in node.findall("./Property"):
            if not prop.attrib.get("name"):
                raise CalciteProtocolError(
                    "Calcite logical-plan Property has no name attribute"
                )
        for child in inputs:
            if child.tag != "RelNode":
                raise CalciteProtocolError(
                    "Calcite logical-plan Inputs contains a non-RelNode element"
                )
            cls._validate_plan_xml(child)

# Example usage
if __name__ == "__main__":
    client = CalciteClient("http://localhost:8080/plan/")
    
    # SQL query to analyze
    db_path = "/home/qrh/data/code/SQL-Verifier/data/bird/dev/dev_databases/california_schools/california_schools.sqlite"
    
    # question: Among the schools with the average score in Math over 560 in the SAT test, how many schools are directly charter-funded?
    sql = """
        SELECT 
            COUNT(T2.`School Code`) 
        FROM 
            satscores AS T1 INNER JOIN frpm AS T2 
            ON T1.cds = T2.CDSCode 
        WHERE 
            T1.AvgScrMath > 560 AND T2.`Charter Funding Type` = 'Directly funded'
    """
    
    # db_path = "/home/qrh/data/code/SQL-Verifier/data/spider/train/train_databases/insurance_policies/insurance_policies.sqlite"
    # sql = "SELECT Amount_Settled, Amount_Claimed FROM Claims ORDER BY Amount_Settled ASC LIMIT 1"
    
    # db_path = "/home/qrh/data/code/SQL-Verifier/data/spider/train/train_databases/icfp_1/icfp_1.sqlite"
    # sql = "SELECT T1.lname FROM Authors AS T1 JOIN Authorship AS T2 ON T1.authID = T2.authID JOIN Papers AS T3 ON T2.paperID = T3.paperID WHERE T3.title = 'Binders Unbound'"

    # db_path = "/home/qrh/data/code/SQL-Verifier/data/bird/dev/dev_databases/california_schools/california_schools.sqlite"
    # sql = "SELECT T1.Website FROM schools AS T1 INNER JOIN ( SELECT CDSCode FROM schools WHERE AdmFName1 = 'Mike' AND AdmLName1 = 'Larson' UNION SELECT CDSCode FROM schools WHERE AdmFName1 = ' Dante' AND AdmLName1 = 'Alvarez' ) AS T2 ON T1.CDSCode = T2.CDSCode"

    # db_path = "/home/qrh/data/bird/dev/dev_databases/debit_card_specializing/debit_card_specializing.sqlite"
    # sql = "SELECT p.Description FROM products p JOIN transactions_1k t ON p.ProductID = t.ProductID GROUP BY p.Description ORDER BY SUM(t.Amount) DESC LIMIT 10"

    # db_path = "/home/qrh/data/code/SQL-Verifier/data/bird/dev/dev_databases/student_club/student_club.sqlite"
    # sql = "SELECT zip_code FROM zip_code WHERE state = 'PR' AND type = 'PO Box'"

    db_path = "/home/qrh/data/code/SQL-Verifier/data/bird/dev/dev_databases/california_schools/california_schools.sqlite"
    sql = """SELECT s.School, s.Phone, satscores.AvgScrWrite
    FROM schools s
        JOIN satscores 
        ON s.CDSCode = satscores.cds
    WHERE s.OpenDate > '1991-12-31' 
        OR s.ClosedDate < '2000-01-01'"""

    # Get and print the query plan
    logical_plan = client.sql_to_logical_plan(db_path, sql, format="text")
    print(logical_plan)
