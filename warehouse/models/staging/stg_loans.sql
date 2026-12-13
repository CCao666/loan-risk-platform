select
    trim(id) as loan_id,
    trim(loan_status) as loan_status,
    {{ loan_month('issue_d') }} as issue_date,
    {{ loan_month('earliest_cr_line') }} as earliest_credit_date,

    {{ loan_number('loan_amnt') }} as loan_amnt,
    {{ loan_number('term') }}::integer as term_months,
    {{ loan_number('int_rate') }} as int_rate,
    {{ loan_number('installment') }} as installment,
    {{ loan_number('annual_inc') }} as annual_inc,
    case
        when emp_length like '10+%' then 10
        when emp_length like '<%' then 0
        else {{ loan_number('emp_length') }}::integer
    end as emp_length_years,

    nullif(trim(grade), '') as grade,
    nullif(upper(trim(home_ownership)), '') as home_ownership,
    nullif(trim(verification_status), '') as verification_status,
    nullif(trim(purpose), '') as purpose,
    nullif(trim(addr_state), '') as addr_state,
    nullif(trim(application_type), '') as application_type,

    {{ loan_number('dti') }} as dti,
    {{ loan_number('delinq_2yrs') }} as delinq_2yrs,
    {{ loan_number('fico_range_low') }} as fico_range_low,
    {{ loan_number('fico_range_high') }} as fico_range_high,
    {{ loan_number('inq_last_6mths') }} as inq_last_6mths,
    {{ loan_number('open_acc') }} as open_acc,
    {{ loan_number('pub_rec') }} as pub_rec,
    {{ loan_number('revol_bal') }} as revol_bal,
    {{ loan_number('revol_util') }} as revol_util,
    {{ loan_number('total_acc') }} as total_acc,
    {{ loan_number('mort_acc') }} as mort_acc,
    {{ loan_number('pub_rec_bankruptcies') }} as pub_rec_bankruptcies
from {{ source('raw', 'lending_club_loans') }}
