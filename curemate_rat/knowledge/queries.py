"""
CureMate RAT — Pre-built Medical Cypher Queries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Parameterised Cypher queries that the Neo4j medical retriever uses
for multi-hop graph traversal.  Every method returns a ``(cypher, params)``
tuple suitable for ``session.run(cypher, **params)``.

Query categories
----------------
1. **Direct interactions** — given drug names, find all pairwise interactions
2. **Transitive / CYP450 interactions** — drugs sharing a metabolic enzyme
3. **Contraindication check** — drug vs. patient conditions
4. **Allergy cross-reactivity** — drug-class-based allergy detection
5. **Clinical pathway** — condition → recommended drugs + alternatives
6. **Dosage adjustments** — renal / hepatic / age-based
7. **Full patient safety scan** — combines 1-4 in one traversal
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

CypherQuery = Tuple[str, Dict[str, Any]]


class MedicalQueries:
    """Factory for parameterised medical Cypher queries."""

    # ── 1. Direct drug-drug interactions ─────────────────────────────
    @staticmethod
    def drug_drug_interactions(drug_names: List[str]) -> CypherQuery:
        """Pairwise interactions among a list of drug names.

        Returns interaction details including severity, mechanism,
        clinical effect, and recommendation.
        """
        cypher = """
        UNWIND $drugs AS d1_name
        UNWIND $drugs AS d2_name
        WITH d1_name, d2_name WHERE d1_name < d2_name
        MATCH (d1:Drug)-[r:INTERACTS_WITH]-(d2:Drug)
        WHERE toLower(d1.name) = toLower(d1_name)
          AND toLower(d2.name) = toLower(d2_name)
        RETURN d1.name        AS drug1,
               d2.name        AS drug2,
               r.severity     AS severity,
               r.mechanism    AS mechanism,
               r.clinical_effect AS clinical_effect,
               r.recommendation  AS recommendation,
               r.source       AS source,
               r.evidence_level  AS evidence_level
        ORDER BY CASE r.severity
                   WHEN 'contraindicated' THEN 0
                   WHEN 'severe'          THEN 1
                   WHEN 'moderate'        THEN 2
                   WHEN 'minor'           THEN 3
                   ELSE 4
                 END
        """
        return cypher, {"drugs": drug_names}

    # ── 2. CYP450 / metabolic pathway conflicts ─────────────────────
    @staticmethod
    def cyp450_interactions(drug_names: List[str]) -> CypherQuery:
        """Find drugs that share a CYP450 enzyme where one is a substrate
        and another is an inhibitor/inducer — indicating a metabolic interaction.
        """
        cypher = """
        UNWIND $drugs AS d1_name
        UNWIND $drugs AS d2_name
        WITH d1_name, d2_name WHERE d1_name <> d2_name
        MATCH (d1:Drug)-[m1:METABOLIZED_BY]->(e:Enzyme)<-[m2:METABOLIZED_BY]-(d2:Drug)
        WHERE toLower(d1.name) = toLower(d1_name)
          AND toLower(d2.name) = toLower(d2_name)
          AND m1.role = 'substrate'
          AND m2.role IN ['inhibitor', 'inducer']
        RETURN DISTINCT
               d1.name   AS substrate_drug,
               d2.name   AS affecting_drug,
               m2.role   AS effect_type,
               e.name    AS enzyme,
               e.description AS enzyme_desc,
               CASE m2.role
                 WHEN 'inhibitor' THEN 'Increased ' + d1.name + ' levels — toxicity risk'
                 WHEN 'inducer'   THEN 'Decreased ' + d1.name + ' levels — reduced efficacy'
               END AS predicted_effect,
               CASE m2.role
                 WHEN 'inhibitor' THEN 'Monitor for ' + d1.name + ' toxicity. Consider dose reduction.'
                 WHEN 'inducer'   THEN 'Monitor for therapeutic failure. Consider dose increase.'
               END AS recommendation
        """
        return cypher, {"drugs": drug_names}

    # ── 3. Drug-disease contraindications ────────────────────────────
    @staticmethod
    def contraindication_check(
        drug_names: List[str], conditions: List[str]
    ) -> CypherQuery:
        """Check if any prescribed drug is contraindicated in the patient's
        chronic conditions.
        """
        cypher = """
        UNWIND $drugs AS drug_name
        UNWIND $conditions AS cond_name
        MATCH (d:Drug)-[r:CONTRAINDICATED_IN]->(c:Condition)
        WHERE toLower(d.name) = toLower(drug_name)
          AND toLower(c.name) = toLower(cond_name)
        RETURN d.name           AS drug,
               c.name           AS condition,
               c.icd10_code     AS icd10,
               r.severity       AS severity,
               r.reason         AS reason,
               r.recommendation AS recommendation
        ORDER BY CASE r.severity
                   WHEN 'contraindicated' THEN 0
                   WHEN 'severe'          THEN 1
                   WHEN 'moderate'        THEN 2
                   ELSE 3
                 END
        """
        return cypher, {"drugs": drug_names, "conditions": conditions}

    # ── 4. Allergy cross-reactivity ──────────────────────────────────
    @staticmethod
    def allergy_check(
        drug_names: List[str], allergies: List[str]
    ) -> CypherQuery:
        """Check if any drug belongs to a class that cross-reacts with
        the patient's known allergies.
        """
        cypher = """
        UNWIND $drugs AS drug_name
        MATCH (d:Drug)-[:CAUSES_ALLERGY]->(a:Allergy)
        WHERE toLower(d.name) = toLower(drug_name)
        WITH d, a
        UNWIND $allergies AS allergy_term
        WHERE toLower(a.name) CONTAINS toLower(allergy_term)
           OR any(cls IN a.cross_reactive_classes WHERE toLower(cls) CONTAINS toLower(allergy_term))
        RETURN d.name            AS drug,
               a.name            AS allergy_type,
               a.cross_reactive_classes AS cross_reactive_classes,
               'CONTRAINDICATED' AS severity,
               d.name + ' belongs to a drug class that cross-reacts with ' + a.name AS reason,
               'DO NOT PRESCRIBE. Find alternative medication.' AS recommendation
        """
        return cypher, {"drugs": drug_names, "allergies": allergies}

    # ── 5. Clinical pathway: condition → recommended drugs ───────────
    @staticmethod
    def treatment_options(condition_name: str) -> CypherQuery:
        """Find all drugs that treat a condition, with their drug class."""
        cypher = """
        MATCH (d:Drug)-[:TREATS]->(c:Condition)
        WHERE toLower(c.name) = toLower($condition)
        OPTIONAL MATCH (d)-[:BELONGS_TO]->(dc:DrugClass)
        RETURN d.name       AS drug,
               d.atc_code   AS atc_code,
               dc.name      AS drug_class,
               c.name       AS condition,
               c.icd10_code AS icd10
        ORDER BY dc.name, d.name
        """
        return cypher, {"condition": condition_name}

    # ── 6. Dosage adjustments ────────────────────────────────────────
    @staticmethod
    def dosage_adjustments(
        drug_names: List[str], conditions: List[str]
    ) -> CypherQuery:
        """Find dose adjustment rules for the patient's drugs + conditions."""
        cypher = """
        UNWIND $drugs AS drug_name
        UNWIND $conditions AS cond_name
        MATCH (d:Drug)-[r:REQUIRES_DOSE_ADJUST]->(c:Condition)
        WHERE toLower(d.name) = toLower(drug_name)
          AND toLower(c.name) = toLower(cond_name)
        RETURN d.name           AS drug,
               c.name           AS condition,
               r.population     AS population,
               r.factor         AS adjustment_factor,
               r.recommendation AS recommendation
        """
        return cypher, {"drugs": drug_names, "conditions": conditions}

    # ── 7. Full patient safety scan (one traversal) ──────────────────
    @staticmethod
    def full_safety_scan(
        drug_names: List[str],
        conditions: List[str],
        allergies: List[str],
    ) -> CypherQuery:
        """Comprehensive safety scan combining interactions, contraindications,
        allergy cross-reactivity, CYP450 conflicts, and dosage adjustments
        in a single multi-part query.

        Returns a list of findings, each with a ``finding_type`` label.
        """
        cypher = """
        // ── Drug-Drug Interactions ──────────────────────────────────
        UNWIND $drugs AS d1_name
        UNWIND $drugs AS d2_name
        WITH d1_name, d2_name WHERE d1_name < d2_name
        OPTIONAL MATCH (d1:Drug)-[r:INTERACTS_WITH]-(d2:Drug)
        WHERE toLower(d1.name) = toLower(d1_name)
          AND toLower(d2.name) = toLower(d2_name)
        WITH collect({
            finding_type: 'drug_interaction',
            drug1: d1.name, drug2: d2.name,
            severity: r.severity,
            detail: r.clinical_effect,
            mechanism: r.mechanism,
            recommendation: r.recommendation,
            source: r.source,
            evidence_level: r.evidence_level
        }) AS ddi_findings

        // ── Drug-Disease Contraindications ──────────────────────────
        UNWIND $drugs AS drug_name
        UNWIND $conditions AS cond_name
        OPTIONAL MATCH (d:Drug)-[ci:CONTRAINDICATED_IN]->(c:Condition)
        WHERE toLower(d.name) = toLower(drug_name)
          AND toLower(c.name) = toLower(cond_name)
        WITH ddi_findings, collect({
            finding_type: 'contraindication',
            drug1: d.name, drug2: null,
            severity: ci.severity,
            detail: ci.reason,
            mechanism: null,
            recommendation: ci.recommendation,
            source: 'contraindication_database',
            evidence_level: null,
            condition: c.name, icd10: c.icd10_code
        }) AS ci_findings

        // ── CYP450 Metabolic Conflicts ──────────────────────────────
        UNWIND $drugs AS d1_name
        UNWIND $drugs AS d2_name
        WITH ddi_findings, ci_findings, d1_name, d2_name
        WHERE d1_name <> d2_name
        OPTIONAL MATCH (d1:Drug)-[m1:METABOLIZED_BY {role: 'substrate'}]->(e:Enzyme)<-[m2:METABOLIZED_BY]-(d2:Drug)
        WHERE toLower(d1.name) = toLower(d1_name)
          AND toLower(d2.name) = toLower(d2_name)
          AND m2.role IN ['inhibitor', 'inducer']
        WITH ddi_findings, ci_findings, collect(DISTINCT {
            finding_type: 'cyp450_conflict',
            drug1: d1.name, drug2: d2.name,
            severity: 'moderate',
            detail: m2.role + ' of ' + e.name + ' by ' + d2.name + ' affects ' + d1.name + ' metabolism',
            mechanism: 'CYP450 enzyme interaction via ' + e.name,
            recommendation: 'Monitor for ' + d1.name + ' toxicity or reduced efficacy',
            source: 'pharmacokinetic_database',
            evidence_level: 'B'
        }) AS cyp_findings

        // ── Allergy Cross-Reactivity ────────────────────────────────
        UNWIND $drugs AS drug_name
        OPTIONAL MATCH (d:Drug)-[:CAUSES_ALLERGY]->(a:Allergy)
        WHERE toLower(d.name) = toLower(drug_name)
        WITH ddi_findings, ci_findings, cyp_findings, d, a
        UNWIND $allergies AS allergy_term
        WITH ddi_findings, ci_findings, cyp_findings, d, a, allergy_term
        WHERE a IS NOT NULL AND (
            toLower(a.name) CONTAINS toLower(allergy_term)
            OR any(cls IN a.cross_reactive_classes WHERE toLower(cls) CONTAINS toLower(allergy_term))
        )
        WITH ddi_findings, ci_findings, cyp_findings, collect(DISTINCT {
            finding_type: 'allergy',
            drug1: d.name, drug2: null,
            severity: 'contraindicated',
            detail: d.name + ' cross-reacts with ' + a.name,
            mechanism: 'Drug-class cross-reactivity',
            recommendation: 'DO NOT PRESCRIBE. Find alternative.',
            source: 'allergy_database',
            evidence_level: 'A'
        }) AS allergy_findings

        // ── Dosage Adjustments ──────────────────────────────────────
        UNWIND $drugs AS drug_name
        UNWIND $conditions AS cond_name
        OPTIONAL MATCH (d:Drug)-[da:REQUIRES_DOSE_ADJUST]->(c:Condition)
        WHERE toLower(d.name) = toLower(drug_name)
          AND toLower(c.name) = toLower(cond_name)
        WITH ddi_findings, ci_findings, cyp_findings, allergy_findings, collect({
            finding_type: 'dosage_adjustment',
            drug1: d.name, drug2: null,
            severity: 'moderate',
            detail: da.population + ' population — adjust by ' + da.factor,
            mechanism: null,
            recommendation: da.recommendation,
            source: 'dosing_guidelines',
            evidence_level: null,
            condition: c.name
        }) AS dose_findings

        // ── Combine all findings ────────────────────────────────────
        WITH ddi_findings + ci_findings + cyp_findings + allergy_findings + dose_findings AS all_findings
        UNWIND all_findings AS f
        WITH f WHERE f.drug1 IS NOT NULL
        RETURN f.finding_type    AS finding_type,
               f.drug1           AS drug1,
               f.drug2           AS drug2,
               f.severity        AS severity,
               f.detail          AS detail,
               f.mechanism       AS mechanism,
               f.recommendation  AS recommendation,
               f.source          AS source,
               f.evidence_level  AS evidence_level
        ORDER BY CASE f.severity
                   WHEN 'contraindicated' THEN 0
                   WHEN 'severe'          THEN 1
                   WHEN 'moderate'        THEN 2
                   WHEN 'minor'           THEN 3
                   ELSE 4
                 END
        """
        return cypher, {
            "drugs": drug_names,
            "conditions": conditions,
            "allergies": allergies,
        }

    # ── 8. Drug class lookup ─────────────────────────────────────────
    @staticmethod
    def drug_class_for(drug_names: List[str]) -> CypherQuery:
        """Get the drug class for each prescribed drug."""
        cypher = """
        UNWIND $drugs AS drug_name
        MATCH (d:Drug)-[:BELONGS_TO]->(dc:DrugClass)
        WHERE toLower(d.name) = toLower(drug_name)
        RETURN d.name     AS drug,
               d.atc_code AS atc_code,
               dc.name    AS drug_class,
               dc.description AS class_description
        """
        return cypher, {"drugs": drug_names}

    # ── 9. Find alternative drugs for a condition ────────────────────
    @staticmethod
    def find_alternatives(
        drug_to_replace: str, condition: str, exclude_classes: List[str] | None = None
    ) -> CypherQuery:
        """When a drug is contraindicated, find alternatives that treat
        the same condition but belong to a different drug class.
        """
        exclude = exclude_classes or []
        cypher = """
        MATCH (d:Drug)-[:TREATS]->(c:Condition)
        WHERE toLower(c.name) = toLower($condition)
          AND toLower(d.name) <> toLower($exclude_drug)
        OPTIONAL MATCH (d)-[:BELONGS_TO]->(dc:DrugClass)
        WITH d, dc, c
        WHERE NOT dc.name IN $exclude_classes
        // Exclude drugs that are themselves contraindicated for this condition
        OPTIONAL MATCH (d)-[ci:CONTRAINDICATED_IN]->(c)
        WITH d, dc, c, ci
        WHERE ci IS NULL
        RETURN d.name       AS drug,
               d.atc_code   AS atc_code,
               dc.name      AS drug_class,
               c.name       AS condition
        ORDER BY dc.name, d.name
        """
        return cypher, {
            "condition": condition,
            "exclude_drug": drug_to_replace,
            "exclude_classes": exclude,
        }
