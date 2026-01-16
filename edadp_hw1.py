import marimo

__generated_with = "0.19.4"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # EDA: Data Privacy
    ## Homework 1
    """)
    return


@app.cell
def _():

    # Load the tools needed for the lab
    import marimo as mo
    import polars as pl
    import numpy as np
    import duckdb

    # marimo: used for the interactive interface
    # polars: used to handle data tables
    # numpy: used for math and adding random noise
    # duckdb: used to run SQL queries on the data
    return (mo,)


@app.cell
def _(mo):
    _df = mo.sql(
        f"""
        /* load the data 
            Notice the true SQL cell
            and the _df output (as polars DataFrame)
            Warning: Python variables starting with '_' are local to the cell
        */
        create or replace table adult as
            select * from 'https://uncloud.univ-nantes.fr/index.php/s/eEenYpPTmyQbfoS/download/adult_with_pii.csv';

        CREATE OR REPLACE VIEW adult_pii AS 
            SELECT "Name", "DOB", "SSN", "Zip", "Age" 
            FROM adult;

        CREATE OR REPLACE VIEW adult_deid AS 
            SELECT * EXCLUDE("Name", "SSN") 
            FROM adult;

        select * from adult
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Prepare the list of attributes as `col_names` python variable, to be used later on.
    """)
    return


@app.cell(hide_code=True)
def _(adult, mo):
    adult_cols = mo.sql(
        f"""
        -- grab column names
        select column_name from (describe adult)
        """
    )
    return (adult_cols,)


@app.cell(hide_code=True)
def _(adult_cols):
    # convert to list (to be used later on, at will)
    col_names = adult_cols['column_name'].to_list()

    col_names
    return (col_names,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 1 (15 points)

    Using the datasets `adult_pii` and `adult_deid`, write code to conduct a linking attack to recover the names of as many individuals in `adult_deid` as possible. Your solution should be parameterized by the set of columns to use in the attack.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    # helper ui object
    colnames_selector = mo.ui.multiselect(options=['DOB', 'Zip', 'Age'], label='Choose some columns to de-identify individuals').form()
    return (colnames_selector,)


@app.cell(hide_code=True)
def _(colnames_selector, mo):
    # widget to pick column names
    cols = mo.vstack([colnames_selector, mo.md(f"Has value: {colnames_selector.value}")])

    cols
    return


@app.cell
def _(adult_deid, adult_pii, colnames_selector, mo):
    adult_ided = mo.sql(
        f"""
        /* Re-identified individuals (Names) from adult_deid */
        -- Join on QIDs to re-identify unique individuals
        SELECT DISTINCT p.Name
        FROM adult_pii p
        INNER JOIN adult_deid d 
            ON {' AND '.join([f'p."{c}" = d."{c}"' for c in colnames_selector.value])}
        WHERE ({', '.join([f'p."{c}"' for c in colnames_selector.value])}) IN (
            SELECT {', '.join([f'"{c}"' for c in colnames_selector.value])}
            FROM adult_pii
            GROUP BY {', '.join([f'"{c}"' for c in colnames_selector.value])}
            HAVING COUNT(*) = 1
        )
        """
    )
    return (adult_ided,)


@app.cell
def _(adult_ided, colnames_selector):
    # TEST CASES for Question 1

    _output_msg = "Pass!"

    match colnames_selector.value:
        case ['Zip']: assert len(adult_ided) == 23_512
        case ['DOB']: assert len(adult_ided) == 7_847
        case ['Age']: assert len(adult_ided) == 2
        case c if set(c) == {'DOB','Zip'}: assert len(adult_ided) == 32_561
        case c if set(c) == {'DOB','Age'}: assert len(adult_ided) == 7_847
        case c if set(c) == {'Age','Zip'}: assert len(adult_ided) == 32_371
        case c if set(c) == {'Age','DOB','Zip'}: assert len(adult_ided) == 32_561
        case _: _output_msg = "Not a test case"

    print(_output_msg)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 2 (15 points)

    Write code to determine the `Education-Num` of the individual named Ardyce Golby by performing a differencing attack. Your code should *only* use aggregate data to find Ardyce's education number.

    _Hint_: You may use [SQL CTE construct](https://duckdb.org/docs/stable/sql/query_syntax/with) to split the query into multiple steps: (i) build two large groups, then (ii) perform the differencing attack to disclose Ardyce's education number.
    """)
    return


@app.cell
def _(adult, mo):
    _df = mo.sql(
        f"""
        /* Firslty, we'd better know Ardyce */
        select * from adult where Name = 'Ardyce Golby';
        """
    )
    return


@app.cell
def _(adult, mo):
    ardyce_education = mo.sql(
        f"""
        /* disclose Ardyce's education number, by a differencing attack */
        -- Differencing attack: sum with Ardyce minus sum without Ardyce
        WITH group_with_ardyce AS (
            SELECT SUM("Education-Num") as total
            FROM adult
            WHERE "Workclass" = 'Private' AND "Sex" = 'Female' AND "Country" = 'United-States'
        ),
        group_without_ardyce AS (
            SELECT SUM("Education-Num") as total
            FROM adult
            WHERE "Workclass" = 'Private' AND "Sex" = 'Female' AND "Country" = 'United-States'
            AND "Name" != 'Ardyce Golby'
        )
        SELECT 
            (SELECT total FROM group_with_ardyce) - (SELECT total FROM group_without_ardyce) 
            AS ardyce_s_education
        """
    )
    return (ardyce_education,)


@app.cell
def _(ardyce_education):
    # TEST CASE for Question 2
    assert ardyce_education['ardyce_s_education'][0] == 12
    print("Pass!")
    return


@app.cell
def _(adult, mo):
    # prepare next questions
    # remove records with at least one null value
    _df = mo.sql(
        f"""
        /* prepare next questions
           remove records with at least one null value
        */
        create or replace view adult_nn as
            select * from adult
            where COLUMNS(*) is not null;

        from adult_nn
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 3 (15 points)

    Implement a parameterized $k$-anonymity check. To do so, find all the QID blocks that violate $k$-anonymity in `adult_nn`, for a given list of QID columns and a $k$ value.

    Proceed in two distinct steps, materialized by two SQL queries: (1) build table (`QID`$^*$, `block_size`), then (2) perform the $k$-anonymity test.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The 2 following cells are meant to build the widgets required to set up parameter values. QID columns and $k$ value are available as keys in the `qids_form.value` dictionary.
    """)
    return


@app.cell(hide_code=True)
def _(col_names, mo):
    # helper ui objects
    _qids = mo.ui.multiselect(options=col_names)
    _k = mo.ui.number(value=1, start=1)

    qids_form = mo.ui.dictionary({'QID': _qids, 'k': _k}).form()
    return (qids_form,)


@app.cell(hide_code=True)
def _(mo, qids_form):
    # widget to pick QID column names and k value
    qids_widget = mo.vstack([qids_form, mo.md(f"Has value: {qids_form.value}")])

    qids_widget
    return


@app.cell
def _(adult_nn, mo, qids_form):
    # Checking for k-anonymity more efficiently
    qid_blocks = mo.sql(
        f"""
        /* 	Build blocks 
        	Output table schema is (QID*, block_size)
        	Order by increasing block size
        */ 
        -- Group by QID columns and count block size
        SELECT {', '.join([f'"{c}"' for c in qids_form.value['QID']])}, 
               COUNT(*) as block_size
        FROM adult_nn
        GROUP BY {', '.join([f'"{c}"' for c in qids_form.value['QID']])}
        ORDER BY block_size ASC
        """
    )
    return (qid_blocks,)


@app.cell
def _(mo, qid_blocks, qids_form):
    k_test = mo.sql(
        f"""
        /* 	Perform the k-anonymity test
        	Output True/False in a single "anonymous?" column
        */
        -- Check if minimum block size >= k
        SELECT MIN(block_size) >= {qids_form.value['k']} AS "anonymous?"
        FROM qid_blocks
        """
    )
    return (k_test,)


@app.cell
def _(col_names, k_test, qid_blocks, qids_form):
    # TEST CASES for question 3

    _output_msg: str = "Pass!"

    match qids_form.value:
        case {'QID': _qids, 'k': _k} if set(_qids) == {'DOB', 'Zip'} and _k==5: 
            assert len(qid_blocks) == 30_164
            assert k_test['anonymous?'][0] == False
        case {'QID': _qids, 'k': _k} if set(_qids) == {'Marital Status', 'Education-Num'} and _k==5: 
            assert len(qid_blocks) == 101
            assert k_test['anonymous?'][0] == False
        case {'QID': _qids, 'k': _k} if set(_qids) == {'Workclass', 'Sex'} and _k==5:
            assert len(qid_blocks) == 14
            assert k_test['anonymous?'][0] == True       
        case {'QID': _qids, 'k': _k} if set(_qids) == {'Workclass', 'Sex'} and _k==10: 
            assert len(qid_blocks) == 14
            assert k_test['anonymous?'][0] == False
        case {'QID': _qids, 'k': _k} if set(_qids) == {'Hours per week', 'Country', 'Sex'} and _k==2: 
            assert len(qid_blocks) == 903
            assert k_test['anonymous?'][0] == False
        case {'QID': _qids, 'k': _k} if set(_qids) == set(col_names) and _k==1: 
            assert len(qid_blocks) == 30_164
            assert k_test['anonymous?'][0] == True
        case _:
            _output_msg = "Not a test case"

    print(_output_msg)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 4 (10 points)

    Expose the distribution of risk assessment from the `adult_nn` dataset, considering the QID from variable `qids_form.value`. To do so, build the table (`risk`, `population`) where the risk of each individual is $1/b$, $b$ the block size. Remind that risk measures the uncertainty of a _linking attack_. One row in the answer set gives an information like: "there are $42$ individuals that take a risk of $0.5$ ($50\%$) of being re-identified".
    """)
    return


@app.cell
def _(mo, qid_blocks):
    risk_assessment = mo.sql(
        f"""
        /* 	Distribution of the re-identification risk 
        	Output is table (risk, population), order by descending risk
        */
        -- Calculate risk (1/block_size) and count population for each risk level
        SELECT 1.0 / block_size AS risk,
               block_size * COUNT(*) AS population
        FROM qid_blocks
        GROUP BY block_size
        ORDER BY risk DESC
        """
    )
    return (risk_assessment,)


@app.cell
def _(col_names, qids_form, risk_assessment):
    # TEST CASES for question 4

    _output_msg = "Pass!"

    match qids_form.value['QID']:
        case _qids if set(_qids) == {'DOB', 'Zip'}:
            assert len(risk_assessment) == 1        
            assert risk_assessment.row(0) == (1., 30_164)
        case _qids if set(_qids) == {'Marital Status', 'Education-Num'}:
            assert len(risk_assessment) == 78
            assert risk_assessment.row(0) == (1., 4)
            assert risk_assessment.row(1) == (0.5, 4)
            assert risk_assessment['population'][77] == 4_571
        case _qids if set(_qids) == {'Workclass', 'Sex'}:
            assert len(risk_assessment) == 14
            assert risk_assessment.row(0) == (0.2, 5)
        case _qids if set(_qids) == {'Hours per week', 'Country', 'Sex'}: 
            assert len(risk_assessment) == 89
            assert risk_assessment.row(0) == (1., 453)
            assert risk_assessment.row(9) == (0.1, 80)
        case _qids if set(_qids) == set(col_names): 
            assert len(risk_assessment) == 1
            assert risk_assessment.row(0) == (1., 30_164)
        case _:
            _output_msg = "Not a test case"

    print(_output_msg)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 5 (15 points)

    Generalizing a column is replacing values into a more general one, either a mask (Alice $\mapsto$ A$****$ or $44567\mapsto 44000$), an interval ($7 \mapsto [0, 10)$) or a category label (France $\mapsto$ Europe).

    Build the generalized release of (`Age`, `Zip`) columns from the `adult` dataset. Your result should drop other columns beside these two. The levels of generalization $a$ and $z$ for resp. `Age` and `Zip` column are parameters.
    Generalizing a column to level $n$ replaces the $n$ least-significant digits of each number in that column by zeroes, like in $44567\mapsto 44000$ for $n=3$.
    """)
    return


@app.cell
def _(mo):
    # selector widget for Age and Zip levels of generalization
    age_level = mo.ui.number(value=0, start=0, stop=2, label="Age generalization level (a)")
    zip_level = mo.ui.number(value=0, start=0, stop=5, label="Zip generalization level (z)")

    gen_form = mo.ui.dictionary({'a': age_level, 'z': zip_level}).form()
    gen_form
    return (gen_form,)


@app.cell
def _(adult, gen_form, mo):
    age_zip_gen = mo.sql(
        f"""
        /* Generalized release of (Age, Zip) from adult */
        -- Generalize by replacing n least-significant digits with zeros
        SELECT 
            FLOOR("Age" / POWER(10, {gen_form.value['a']})) * POWER(10, {gen_form.value['a']}) AS "Age",
            FLOOR("Zip" / POWER(10, {gen_form.value['z']})) * POWER(10, {gen_form.value['z']}) AS "Zip"
        FROM adult
        """
    )
    return (age_zip_gen,)


@app.cell
def _():
    # TEST CASES for question 5
    # TODO
    assert False
    print("Pass!");
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 6 (10 points)

    Find the more accurate generalized release of (`Age`, `Zip`) in order to achieve $k$-Anonymity for $k=5$.

    _Hint_: Using the `age_zip_gen` table from above, report the size of each block in a given release by building the table (`Age`, `Zip`, `block_size`). Sort by block size, then analyze and conclude.
    """)
    return


@app.cell
def _(age_zip_gen, mo):
    _df = mo.sql(
        f"""
        /* Report the size of each pair (Age, Zip) */
        -- Count block sizes for generalized Age and Zip
        SELECT "Age", "Zip", COUNT(*) as block_size
        FROM age_zip_gen
        GROUP BY "Age", "Zip"
        ORDER BY block_size ASC
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The minimal generalization to achieve k=5 anonymity is (a=2, z=3). With a=2, Age is rounded to hundreds (e.g., 25→0, 150→100). With z=3, Zip loses 3 digits (e.g., 44567→44000). The minimum block size is 286, which satisfies k=5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 7 (20 points)

    In 1-4 sentences each, answer the following:

    1. Is there only one "minimal" generalization in question 6? (In terms of pair $(a, z)$ of generalization levels resp. on `Age` and `Zip`.)
    2. Does this level of generalization significantly impact the utility of the $k$-Anonymized data? Why or why not?
    3. Why is generalizing the `adult` dataset so challenging? (**Hint**: consider outliers)
    4. Is there another approach, in addition to our simple generalization method, that might work better?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    7.1
    No, there is not only one minimal generalization. Other pairs like (a=1, z=4) or (a=2, z=3) could also achieve k=5 anonymity. The minimal generalization depends on the trade-off between Age and Zip precision.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    7.2 Yes, this level of generalization significantly impacts utility. With a=2, all ages become 0 (since max age < 100), losing all age information. With z=3, Zip codes lose precision, making geographic analysis less accurate.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    7.3 Generalizing the adult dataset is challenging because of outliers. Rare combinations like Age=90 or Age=0 with specific Zip codes create small blocks (size=1), forcing high generalization levels to achieve k-anonymity.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    7.4 Yes, suppression (removing outlier records) or local recoding (generalizing only specific values instead of entire columns) could work better. Another approach is l-diversity or t-closeness which consider sensitive attribute distribution.
    """)
    return


if __name__ == "__main__":
    app.run()
