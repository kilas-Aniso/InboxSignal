import pytest

from inboxsignal.data.companies import company_groups, company_key, company_keys


@pytest.mark.parametrize(
    "a, b",
    [
        ("TD Bank", "TD"),
        ("Sun Life", "Sunlife"),
        ("Sun Life Financial", "Sun Life"),
        ("Alexion (AstraZeneca)", "Alexion"),
        ("SOTI (via recruiting partner)", "SOTI"),
        ("SOTI via recruiting partner", "SOTI"),
        ("Intelcom | Dragonfly", "Intelcom"),
        ("Acme Corp.", "acme"),
        ("The Globex Group", "Globex"),
        ("Société Générale", "Societe Generale"),
        ("Amazon Canada", "Amazon"),
    ],
)
def test_same_company_same_key(a, b):
    assert company_key(a) == company_key(b)


@pytest.mark.parametrize(
    "a, b",
    [("Canada Life", "Life"), ("RBC", "BMO"), ("Bank of Canada", "Bank"), ("Shopify", "Spotify")],
)
def test_different_companies_differ(a, b):
    assert company_key(a) != company_key(b)


def test_suffix_only_name_is_kept():
    assert company_key("Group") == "group"
    assert company_key("Canada") == "canada"


def test_parenthetical_names_are_aliases():
    assert company_keys("Alexion (AstraZeneca)") == {"alexion", "astrazeneca"}
    assert company_keys("SOTI (via recruiting partner)") == {"soti"}


def test_groups_link_parent_and_subsidiary_both_ways():
    names = ["Alexion (AstraZeneca)", "AstraZeneca (Alexion)", "AstraZeneca", "Pfizer"]
    g = company_groups(names)
    assert g["Alexion (AstraZeneca)"] == g["AstraZeneca (Alexion)"] == g["AstraZeneca"]
    assert g["Pfizer"] != g["AstraZeneca"]


def test_groups_are_transitive():
    g = company_groups(["A Co (B Co)", "B Co (C Co)", "C Co", "D Co"])
    assert g["A Co (B Co)"] == g["C Co"]
    assert g["D Co"] != g["C Co"]
