export type JsonRow = Record<string, unknown>

export interface ReportResponse {
  available: boolean
  report: string
  message: string | null
  row_count: number
  data: JsonRow[]
}

export interface AlertResponse extends ReportResponse {
  summary_counts: Record<string, number>
  baseline_comparison: Record<string, number> | null
}

export interface PredictionRequest {
  Age: number
  Annual_Income: number
  Monthly_Inhand_Salary: number
  Num_Bank_Accounts: number
  Num_Credit_Card: number
  Interest_Rate: number
  Num_of_Loan: number
  Delay_from_due_date: number
  Num_of_Delayed_Payment: number
  Changed_Credit_Limit: number
  Num_Credit_Inquiries: number
  Outstanding_Debt: number
  Credit_Utilization_Ratio: number
  Credit_History_Age_Months: number
  Total_EMI_per_month: number
  Amount_invested_monthly: number
  Monthly_Balance: number
  Type_of_Loan: string
  Occupation: string
  Credit_Mix: string
  Payment_of_Min_Amount: string
  Payment_Behaviour: string
}

export interface PredictionResponse {
  predicted_class: number
  predicted_label: string
  confidence: number
  probabilities: Record<string, number>
  model_version: string | null
}
