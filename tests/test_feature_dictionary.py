"""Tests for feature dictionary helpers."""

from __future__ import annotations

import unittest

import pandas as pd

from nhanespy.features import (
    build_excluded_variables_table,
    build_feature_dictionary,
    build_feature_groups_table,
)


class FeatureDictionaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source_variables = pd.DataFrame(
            [
                {
                    "table": "P_DEMO",
                    "variable": "RIDAGEYR",
                    "description": "Age in years",
                    "table_description": "Demographics",
                    "component": "Demographics",
                },
                {
                    "table": "P_GHB",
                    "variable": "LBXGH",
                    "description": "Glycohemoglobin (%)",
                    "table_description": "Glycohemoglobin",
                    "component": "Laboratory",
                },
                {
                    "table": "P_BPXO",
                    "variable": "BPXOSY1",
                    "description": "Systolic - 1st oscillometric reading",
                    "table_description": "Blood Pressure - Oscillometric",
                    "component": "Examination",
                },
            ]
        )
        self.config = {
            "defaults": {"transformation": "raw"},
            "feature_groups": {
                "demographics": {
                    "description": "Demographic predictors",
                    "variables": [
                        {
                            "variable": "RIDAGEYR",
                            "source_table": "P_DEMO",
                            "rationale": "Age is a core risk predictor.",
                        }
                    ],
                }
            },
            "exclusions": {
                "leakage": [
                    {
                        "variable": "LBXGH",
                        "source_table": "P_GHB",
                        "reason": "Direct target component.",
                    }
                ],
                "protocol_pending": [
                    {"variable_group": "dietary", "reason": "Aggregation pending."}
                ],
            },
        }

    def test_build_feature_dictionary_links_source_metadata(self) -> None:
        dictionary = build_feature_dictionary(
            self.config,
            self.source_variables,
            available_columns=["RIDAGEYR"],
        )

        self.assertEqual(dictionary.loc[0, "feature"], "RIDAGEYR")
        self.assertEqual(dictionary.loc[0, "component"], "Demographics")
        self.assertTrue(dictionary.loc[0, "available_in_model_matrix"])
        self.assertTrue(
            {
                "feature",
                "source_variable",
                "source_table",
                "feature_group",
                "description",
                "transformation",
                "inclusion_status",
                "available_in_model_matrix",
            }
            <= set(dictionary.columns)
        )

    def test_build_feature_dictionary_supports_derived_source_variable(self) -> None:
        self.config["feature_groups"]["demographics"]["variables"].append(
            {
                "variable": "BPXOSY_AVG",
                "source_variable": "BPXOSY1",
                "source_table": "P_BPXO",
                "description": "Mean systolic blood pressure.",
                "transformation": "row_mean(BPXOSY1,BPXOSY2,BPXOSY3)",
                "rationale": "Mean systolic pressure is a cardiovascular feature.",
            }
        )

        dictionary = build_feature_dictionary(
            self.config,
            self.source_variables,
            available_columns=["RIDAGEYR", "BPXOSY_AVG"],
        )
        row = dictionary.loc[dictionary["feature"].eq("BPXOSY_AVG")].iloc[0]

        self.assertEqual(row["source_variable"], "BPXOSY1")
        self.assertEqual(row["source_table"], "P_BPXO")
        self.assertEqual(row["component"], "Examination")
        self.assertEqual(row["description"], "Mean systolic blood pressure.")
        self.assertEqual(row["transformation"], "row_mean(BPXOSY1,BPXOSY2,BPXOSY3)")
        self.assertTrue(row["available_in_model_matrix"])

    def test_build_feature_groups_table_counts_selected_variables(self) -> None:
        groups = build_feature_groups_table(self.config)

        self.assertEqual(groups.loc[0, "feature_group"], "demographics")
        self.assertEqual(groups.loc[0, "selected_variable_count"], 1)
        self.assertEqual(
            groups.columns.tolist(),
            [
                "feature_group",
                "description",
                "selected_variable_count",
                "selected_variables",
            ],
        )

    def test_build_excluded_variables_table_adds_pending_groups(self) -> None:
        exclusions = build_excluded_variables_table(
            self.config,
            self.source_variables,
            available_columns=["RIDAGEYR"],
        )

        self.assertEqual(exclusions["exclusion_category"].tolist(), [
            "leakage",
            "protocol_pending",
        ])
        self.assertIn("Glycohemoglobin", exclusions["description"].fillna("").iloc[0])
        self.assertTrue(
            {
                "variable",
                "variable_group",
                "source_table",
                "exclusion_category",
                "reason",
                "description",
                "available_in_model_matrix",
            }
            <= set(exclusions.columns)
        )


if __name__ == "__main__":
    unittest.main()
