with outcomes (loan_status, is_default) as (
    values
        ('Fully Paid', 0),
        ('Charged Off', 1),
        ('Default', 1),
        ('Does not meet the credit policy. Status:Fully Paid', 0),
        ('Does not meet the credit policy. Status:Charged Off', 1)
)

select
    loans.loan_id,
    loans.issue_date,
    extract(year from loans.issue_date)::integer as issue_year,
    loans.loan_status,
    outcomes.is_default,
    loans.loan_amnt,
    loans.term_months,
    loans.int_rate,
    loans.installment,
    loans.grade,
    loans.emp_length_years,
    loans.home_ownership,
    loans.annual_inc,
    loans.verification_status,
    loans.purpose,
    loans.addr_state,
    loans.application_type,
    loans.dti,
    loans.delinq_2yrs,
    loans.fico_range_low,
    loans.fico_range_high,
    loans.inq_last_6mths,
    loans.open_acc,
    loans.pub_rec,
    loans.revol_bal,
    loans.revol_util,
    loans.total_acc,
    loans.mort_acc,
    loans.pub_rec_bankruptcies,
    round((loans.issue_date - loans.earliest_credit_date) / 365.25, 2)::double precision
        as credit_history_years
from {{ ref('stg_loans') }} as loans
inner join outcomes using (loan_status)
